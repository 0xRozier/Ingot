#!/usr/bin/env python3
"""Canonical KL benchmark aligned with eval_smoke protocol.

Computes KL(teacher || model) on answer tokens using pure PyTorch forward passes.
No vLLM or llama-states needed. Models loaded sequentially for memory efficiency.

Matches the official protocol:
- Same tokenizer rendering (apply_chat_template)
- Same KL direction: KL(teacher || model) = sum(p_teacher * (log_teacher - log_model))
- Same aggregation: per-domain weighted by answer token count, domains by sample count
- Same answer token scope: all answer tokens (len(answer) predictions)

Usage:
  # Sanity check: genesis vs genesis -> KL must be ~0
  python work/canonical_eval.py --teacher models/teacher \
    --king models/genesis --challenger models/genesis

  # Eval a candidate against genesis
  python work/canonical_eval.py --teacher models/teacher \
    --king models/genesis --challenger work/layerwise_kd_run

  # With custom samples
  python work/canonical_eval.py --teacher models/teacher \
    --king models/genesis --challenger work/out --data eval.jsonl --samples 20
"""

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingot"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingot" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from loguru import logger

# ── Per-domain answer budgets (from eval_service/config.py DOMAIN_MAX_TOKENS) ─

DOMAIN_MAX_ANSWER = {
    "function_calling": 4096,
    "policy_tool_use": 4096,
    "instruction_following": 12288,
    "long_context": 4096,
    "date_time": 8192,
    "math": 8192,
    "knowledge": 8192,
    "science_hard": 12288,
    "competitive_coding": 8192,
    "reasoning": 12288,
    "terminal": 4096,
    "swe": 4096,
}

# Official validator context window (eval_service/config.py MAX_MODEL_LEN)
MAX_MODEL_LEN = 36864

# ── Built-in prompts (same as eval_smoke.py) ───────────────────────────────

BUILTIN_PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is 17 * 23? Show your steps.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
]


@dataclass
class Sample:
    id: str
    messages: list[dict[str, Any]]
    domain: str = "general"
    tools: list[dict[str, Any]] | None = None


@dataclass
class TokenizedSample:
    sample: Sample
    prompt: list[int]
    answer: list[int]


@dataclass
class Sums:
    """Matches eval_service.metrics.Sums: KL and top1 summed over a sample's answer tokens."""
    predictions: int
    kl: float = 0.0
    top1: float = 0.0

    @property
    def kl_per_token(self) -> float:
        return self.kl / max(self.predictions, 1)


# ── Scoring (matches eval_service.run.by_domain) ───────────────────────────

def by_domain(sums: list[tuple[str, Sums]]) -> float:
    """Official aggregation: per-domain KL weighted by token count, domains by sample count."""
    totals: dict[str, list[float]] = {}
    for domain, s in sums:
        t = totals.setdefault(domain, [0.0, 0.0, 0.0])
        t[0] += s.kl
        t[1] += s.predictions
        t[2] += 1
    n = sum(t[2] for t in totals.values())
    if n == 0:
        return float("inf")
    return sum(t[2] / n * t[0] / max(t[1], 1) for t in totals.values())


def per_domain_breakdown(sums: list[tuple[str, Sums]]) -> str:
    """Format per-domain KL breakdown string."""
    totals: dict[str, list[float]] = {}
    for domain, s in sums:
        t = totals.setdefault(domain, [0.0, 0.0, 0.0])
        t[0] += s.kl
        t[1] += s.predictions
        t[2] += 1
    parts = []
    for domain in sorted(totals):
        t = totals[domain]
        kl = t[0] / max(t[1], 1)
        parts.append(f"{domain}={kl:.4f} ({int(t[2])} samples, {int(t[1])} tokens)")
    return ", ".join(parts)


# ── Sample loading ──────────────────────────────────────────────────────────

def _prompt_limit(domain: str) -> int:
    """Max prompt tokens for a domain: total context minus answer budget (matches official fits())."""
    return MAX_MODEL_LEN - DOMAIN_MAX_ANSWER.get(domain, 4096)


def load_samples(path: Path | None, n: int, tokenizer: Any = None) -> list[Sample]:
    """Load samples from JSONL or use builtins.

    When n=0 and path is given, loads all samples from the file.
    If tokenizer is provided, skips samples whose prompt exceeds the
    official validator's limit: MAX_MODEL_LEN - answer_budget(domain).
    """
    if path is not None:
        samples = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                samples.append(Sample(
                    id=row["id"],
                    messages=row["messages"],
                    domain=row.get("domain", "general"),
                    tools=row.get("tools"),
                ))
        if n > 0:
            samples = samples[:n]
        # Filter by prompt length if tokenizer available
        if tokenizer is not None:
            before = len(samples)
            filtered = []
            for s in samples:
                prompt_ids = render(tokenizer, s)
                limit = _prompt_limit(s.domain)
                if len(prompt_ids) <= limit:
                    filtered.append(s)
                else:
                    logger.warning("  Skip {} [{}]: {} tokens > limit {} (MAX_MODEL_LEN={} - budget={})",
                                   s.id, s.domain, len(prompt_ids), limit,
                                   MAX_MODEL_LEN, DOMAIN_MAX_ANSWER.get(s.domain, 4096))
            skipped = before - len(filtered)
            if skipped:
                logger.warning("Skipped {} / {} samples exceeding official prompt limit", skipped, before)
            samples = filtered
        return samples
    return [
        Sample(f"s{i}", [{"role": "user", "content": BUILTIN_PROMPTS[i % len(BUILTIN_PROMPTS)]}])
        for i in range(max(n, 4))
    ]


def render(tokenizer: Any, sample: Sample) -> list[int]:
    """Prompt token ids — same rendering as eval_smoke."""
    text = tokenizer.apply_chat_template(
        sample.messages, tools=sample.tools, tokenize=False, add_generation_prompt=True,
    )
    return tokenizer.encode(text, add_special_tokens=False)


# ── Teacher answer generation ───────────────────────────────────────────────

@torch.no_grad()
def generate_answer(model: Any, prompt_ids: list[int], max_new: int, device: torch.device) -> list[int]:
    """Greedy generation (deterministic). For canonical benchmark reproducibility."""
    input_ids = torch.tensor([prompt_ids], device=device)
    out = model.generate(
        input_ids,
        max_new_tokens=max_new,
        do_sample=False,  # greedy for reproducibility
        use_cache=True,
    )
    return out[0, len(prompt_ids):].tolist()


# ── Logprobs computation ───────────────────────────────────────────────────

# Threshold for switching to KV-cache-based logprobs (saves ~10GB for long prompts)
_LONG_PROMPT_THRESHOLD = 4096


@torch.no_grad()
def get_answer_logprobs(
    model: Any, prompt_ids: list[int], answer_ids: list[int], device: torch.device,
) -> torch.Tensor:
    """Log-probabilities at answer positions: [len(answer), vocab_size] in float32 on CPU.

    Position i (0-indexed from first answer prediction) predicts answer_ids[i].
    - Row 0: logprobs from the last prompt token, predicting answer[0]
    - Row len(answer)-1: logprobs from answer[-2], predicting answer[-1]

    For long prompts (> _LONG_PROMPT_THRESHOLD), uses a two-phase approach:
    1. Process prompt tokens to build KV cache (discards logits immediately)
    2. Forward the last prompt token + answer tokens using KV cache
    This avoids materializing a [prompt_len, vocab_size] logits tensor.
    """
    if len(prompt_ids) > _LONG_PROMPT_THRESHOLD:
        return _get_answer_logprobs_kv(model, prompt_ids, answer_ids, device)

    full_ids = torch.tensor([prompt_ids + answer_ids], device=device)
    logits = model(full_ids).logits  # [1, seq, vocab]
    # positions predicting answer tokens: [len(prompt)-1, len(prompt)+len(answer)-1)
    start = len(prompt_ids) - 1
    end = start + len(answer_ids)
    answer_logits = logits[0, start:end].float()  # [len(answer), vocab]
    return F.log_softmax(answer_logits, dim=-1).cpu()


@torch.no_grad()
def _get_answer_logprobs_kv(
    model: Any, prompt_ids: list[int], answer_ids: list[int], device: torch.device,
) -> torch.Tensor:
    """Memory-efficient logprobs using KV cache for long prompts.

    Phase 1: Process prompt[:-1] in chunks, keeping only KV cache.
    Phase 2: Forward [prompt[-1]] + answer_ids using the KV cache.
    Only the phase-2 logits are materialized: [1+len(answer), vocab].
    """
    # Phase 1: build KV cache from prompt[:-1] (no logits needed)
    prefix = prompt_ids[:-1]
    past_kv = None
    chunk_size = 2048
    for i in range(0, len(prefix), chunk_size):
        chunk = torch.tensor([prefix[i:i + chunk_size]], device=device)
        out = model(chunk, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        del out  # free logits for this chunk immediately

    # Phase 2: forward last prompt token + answer tokens → logits for answer predictions
    continuation = torch.tensor([prompt_ids[-1:] + answer_ids], device=device)
    out = model(continuation, past_key_values=past_kv, use_cache=False)
    # out.logits shape: [1, 1 + len(answer), vocab]
    # Position 0: predicts answer[0] (from last prompt token)
    # Position i: predicts answer[i]
    answer_logits = out.logits[0, :len(answer_ids)].float()
    del out, past_kv
    return F.log_softmax(answer_logits, dim=-1).cpu()


# ── KL computation (matches eval_service.metrics.compare) ──────────────────

def compute_kl(teacher_logprobs: torch.Tensor, model_logprobs: torch.Tensor) -> Sums:
    """KL(teacher || model) summed over tokens. Same math as metrics.compare."""
    teacher_p = teacher_logprobs.exp()
    kl_per_token = (teacher_p * (teacher_logprobs - model_logprobs)).sum(dim=-1)  # [n_tokens]
    top1 = (teacher_logprobs.argmax(-1) == model_logprobs.argmax(-1)).sum().item()
    return Sums(
        predictions=teacher_logprobs.shape[0],
        kl=kl_per_token.sum().item(),
        top1=float(top1),
    )


# ── Model loading helpers ──────────────────────────────────────────────────

def load_teacher(teacher_dir: Path, device: torch.device) -> Any:
    from transformers import AutoModelForCausalLM
    logger.info("Loading teacher from {}", teacher_dir)
    model = AutoModelForCausalLM.from_pretrained(
        str(teacher_dir), dtype=torch.bfloat16,
    ).to(device).eval()
    return model


def _load_gguf_to_gpu(gguf_path: Path, teacher_dir: Path, device: torch.device) -> Any:
    """Load GGUF student progressively to GPU to avoid CPU OOM on low-RAM nodes."""
    import torch.nn as nn
    from miner.ternary.model import (
        PrismLinear, fwht, read_pq2, signs_for, row_perm,
        linear_map, small_map, small_tensors, set_module, set_param, GROUP,
    )
    from common.gguf import read_header
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    g = read_header(gguf_path)
    cfg = AutoConfig.from_pretrained(teacher_dir)
    text = getattr(cfg, "text_config", cfg)
    text.dtype = torch.bfloat16
    layer_types = list(text.layer_types)

    with init_empty_weights():
        model = Qwen3_5ForCausalLM._from_config(
            text, attn_implementation="sdpa", dtype=torch.bfloat16
        )

    # Embedding
    logger.info("  Loading embedding...")
    codes, scales = read_pq2(gguf_path, g, "token_embd.weight")
    block, signs = signs_for(g, "token_embd.weight")
    vocab, hidden = codes.shape
    emb = torch.empty((vocab, hidden), dtype=torch.bfloat16, device=device)
    chunk = 4096
    for s in range(0, vocab, chunk):
        e = min(s + chunk, vocab)
        rows_chunk = codes[s:e].float() * scales[s:e].float().repeat_interleave(GROUP, dim=1)
        emb[s:e] = (fwht(rows_chunk, block) * signs).to(torch.bfloat16)
        del rows_chunk
    del codes, scales, signs
    model.model.embed_tokens = nn.Embedding.from_pretrained(
        emb, freeze=True, padding_idx=text.pad_token_id
    )
    gc.collect()

    # Folded linears
    logger.info("  Loading folded linears...")
    lmap = linear_map(layer_types)
    for i, (hf_path, gname) in enumerate(lmap.items()):
        codes, scales_t = read_pq2(gguf_path, g, gname)
        perm = row_perm(gname, text)
        if perm is not None:
            codes, scales_t = codes[perm], scales_t[perm]
        blk, sgn = signs_for(g, gname)
        pl = PrismLinear(codes, scales_t, sgn, blk, False, torch.bfloat16, "exact")
        pl.to(device)
        set_module(model, hf_path, pl)
        del codes, scales_t, sgn
        if (i + 1) % 50 == 0:
            gc.collect()
            logger.info("  ... {}/{} linears loaded", i + 1, len(lmap))
    gc.collect()

    # Small tensors
    logger.info("  Loading small tensors...")
    sm = small_map(layer_types)
    values = small_tensors(gguf_path, g, text)
    for hf_path, v in values.items():
        set_param(model, hf_path, nn.Parameter(v.to(torch.bfloat16).to(device), requires_grad=False))
    del values
    gc.collect()

    # Conv bias
    for i, kind in enumerate(layer_types):
        if kind == "linear_attention":
            conv = model.model.layers[i].linear_attn.conv1d
            if conv.bias is not None:
                conv.bias = nn.Parameter(
                    torch.zeros(conv.bias.shape, dtype=torch.bfloat16, device=device),
                    requires_grad=False,
                )

    # Rotary embedding
    model.model.rotary_emb = type(model.model.rotary_emb)(config=text).to(device)

    left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if left:
        raise RuntimeError(f"{len(left)} parameters still on meta device: {left[:5]}")

    n_prism = sum(1 for m in model.modules() if isinstance(m, PrismLinear))
    logger.info("  GGUF loaded: {} PrismLinears on GPU", n_prism)
    return model.eval()


def load_student(model_dir: Path, teacher_dir: Path, device: torch.device) -> Any:
    """Load a GGUF student or a safetensors model."""
    # Handle direct GGUF file path
    if model_dir.is_file() and model_dir.suffix == ".gguf":
        logger.info("Loading GGUF student from {}", model_dir)
        return _load_gguf_to_gpu(model_dir, teacher_dir, device)
    # Handle directory containing GGUF
    gguf_files = list(model_dir.glob("*.gguf")) if model_dir.is_dir() else []
    if gguf_files:
        logger.info("Loading GGUF student from {}", gguf_files[0])
        return _load_gguf_to_gpu(gguf_files[0], teacher_dir, device)
    else:
        # Safetensors model (e.g., the teacher itself as a student for self-eval)
        return load_teacher(model_dir, device)


def unload(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Canonical KL benchmark")
    p.add_argument("--teacher", type=Path, required=True, help="Teacher model dir")
    p.add_argument("--king", type=Path, required=True, help="King model dir (safetensors or GGUF dir)")
    p.add_argument("--challenger", type=Path, required=True, help="Challenger model dir")
    p.add_argument("--data", type=Path, default=None, help="JSONL samples file")
    p.add_argument("--samples", type=int, default=None, help="Number of samples (default: all when --data given, 4 for builtins)")
    p.add_argument("--max-answer", type=int, default=512, help="Global max answer tokens cap (per-domain budgets apply under this)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None, help="Output JSONL for per-sample records")
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/canonical_eval_cache"),
                   help="Dir for teacher answers + logprobs between phases")
    args = p.parse_args()

    device = torch.device(args.device)
    logger.info("Device: {}, CUDA: {}", device, torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("GPU: {}, VRAM: {:.1f} GB",
                     torch.cuda.get_device_name(0),
                     torch.cuda.get_device_properties(0).total_memory / 1e9)

    # ── Load tokenizer ──
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.teacher))
    logger.info("Tokenizer loaded, vocab_size={}", tokenizer.vocab_size)

    # ── Load and render samples ──
    # Default: all samples when --data given, 4 for builtins
    n_samples = args.samples if args.samples is not None else (0 if args.data else 4)
    samples = load_samples(args.data, n_samples, tokenizer=tokenizer)
    logger.info("Loaded {} samples", len(samples))

    # ── Phase 1: Teacher generates answers + computes logprobs ──
    # Run in a subprocess so CUDA memory is fully released afterwards
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_meta = args.cache_dir / "meta.json"

    if not cache_meta.exists():
        logger.info("=== Phase 1: Teacher generation (subprocess) ===")
        _run_teacher_phase(args, samples, tokenizer, device, n_samples)
    else:
        logger.info("=== Phase 1: Using cached teacher answers from {} ===", args.cache_dir)

    # Load cached teacher metadata (logprobs loaded on-demand to avoid RAM OOM)
    meta = json.loads(cache_meta.read_text())
    tokenized: list[TokenizedSample] = []
    teacher_lp_paths: list[Path] = []

    for entry in meta["samples"]:
        sample = next(s for s in samples if s.id == entry["sample_id"])
        ts = TokenizedSample(sample, entry["prompt"], entry["answer"])
        tokenized.append(ts)
        safe_id = entry["sample_id"].replace("/", "_")
        teacher_lp_paths.append(args.cache_dir / f"teacher_lp_{safe_id}.pt")

    logger.info("Found {} cached teacher samples", len(tokenized))

    # ── Phase 2: Evaluate each model (in subprocess per model) ──
    results: dict[str, list[tuple[str, Sums]]] = {}
    records: list[dict[str, Any]] = []

    for role, model_dir in [("king", args.king), ("challenger", args.challenger)]:
        logger.info("=== Phase 2: Evaluating {} ({}) ===", role, model_dir)
        role_sums = _run_student_phase(
            role, model_dir, args.teacher, tokenized, teacher_lp_paths, device,
        )
        results[role] = role_sums

        for i, ((domain, sums), ts) in enumerate(zip(role_sums, tokenized)):
            logger.info("  {}: sample {} [{}]: KL/token={:.6f}, top1={:.3f}",
                         role, ts.sample.id, domain,
                         sums.kl_per_token,
                         sums.top1 / max(sums.predictions, 1))
            existing = next((r for r in records if r["sample_id"] == ts.sample.id), None)
            if existing is None:
                existing = {
                    "sample_id": ts.sample.id,
                    "domain": ts.sample.domain,
                    "prompt_tokens": len(ts.prompt),
                    "answer_tokens": len(ts.answer),
                    "runs": {},
                }
                records.append(existing)
            existing["runs"][role] = {
                "kl": round(sums.kl / max(sums.predictions, 1), 7),
                "top1_agreement": round(sums.top1 / max(sums.predictions, 1), 7),
            }

        kl = by_domain(role_sums)
        logger.info(">>> {} KL = {:.6f}", role, kl)

    # ── Results ──
    logger.info("=" * 60)
    logger.info("RESULTS:")
    for role in ("king", "challenger"):
        kl = by_domain(results[role])
        logger.info("  {:12s} KL = {:.6f}", role, kl)
        logger.info("  Per-domain: {}", per_domain_breakdown(results[role]))

    king_kl = by_domain(results["king"])
    challenger_kl = by_domain(results["challenger"])

    for margin in (0.03, 0.05, 0.10):
        needed = margin * king_kl
        won = king_kl - challenger_kl >= needed
        logger.info("  margin={:.0%}: needed={:.6f}, delta={:.6f}, won={}",
                     margin, needed, king_kl - challenger_kl, won)

    if args.king == args.challenger:
        delta = abs(king_kl - challenger_kl)
        logger.info("  SELF-EVAL: delta={:.10f} (should be ~0)", delta)
        if delta > 1e-6:
            logger.warning("  WARNING: self-eval delta > 1e-6, something is wrong!")

    if args.out:
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        logger.info("Per-sample records written to {}", args.out)
    else:
        for r in records:
            print(json.dumps(r, ensure_ascii=False))


def _run_teacher_phase(args, samples, tokenizer, device, n_samples):
    """Run teacher in a subprocess to guarantee full CUDA memory release."""
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, __file__, "--_teacher-phase",
         str(args.teacher), str(args.cache_dir), str(args.max_answer),
         str(args.device), str(args.data or ""), str(n_samples)],
        capture_output=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Teacher phase failed with exit code {result.returncode}")


def _max_answer_for(domain: str, global_cap: int) -> int:
    """Per-domain answer budget capped by the global --max-answer."""
    domain_budget = DOMAIN_MAX_ANSWER.get(domain, 4096)
    return min(domain_budget, global_cap)


def _teacher_phase_main():
    """Entry point for teacher subprocess."""
    teacher_dir = Path(sys.argv[2])
    cache_dir = Path(sys.argv[3])
    max_answer = int(sys.argv[4])
    device = torch.device(sys.argv[5])
    data_path = Path(sys.argv[6]) if sys.argv[6] else None
    n_samples = int(sys.argv[7])

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(teacher_dir))
    samples = load_samples(data_path, n_samples, tokenizer=tokenizer)

    teacher = load_teacher(teacher_dir, device)

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_entries = []

    for i, sample in enumerate(samples):
        prompt = render(tokenizer, sample)
        sample_max = _max_answer_for(sample.domain, max_answer)
        try:
            answer = generate_answer(teacher, prompt, sample_max, device)
        except torch.cuda.OutOfMemoryError:
            logger.warning("  OOM on sample {}/{} [{}], skipping", i + 1, len(samples), sample.id)
            torch.cuda.empty_cache()
            continue
        logger.info("  Sample {}/{}: prompt={}, answer={} (max_answer={})",
                     i + 1, len(samples), len(prompt), len(answer), sample_max)

        if not answer:
            continue

        try:
            t_lp = get_answer_logprobs(teacher, prompt, answer, device)
        except torch.cuda.OutOfMemoryError:
            logger.warning("  OOM on logprobs for sample {}/{} [{}], skipping", i + 1, len(samples), sample.id)
            torch.cuda.empty_cache()
            continue
        safe_id = sample.id.replace("/", "_")
        torch.save(t_lp, cache_dir / f"teacher_lp_{safe_id}.pt")
        meta_entries.append({
            "sample_id": sample.id,
            "prompt": prompt,
            "answer": answer,
            "domain": sample.domain,
        })

    (cache_dir / "meta.json").write_text(json.dumps({"samples": meta_entries}))
    logger.info("Teacher phase done, {} samples cached", len(meta_entries))


def _run_student_phase(role, model_dir, teacher_dir, tokenized, teacher_lp_paths, device):
    """Evaluate a student model. Loads teacher logprobs on-demand to save RAM."""
    model = load_student(model_dir, teacher_dir, device)
    role_sums: list[tuple[str, Sums]] = []

    for ts, t_lp_path in zip(tokenized, teacher_lp_paths):
        try:
            m_lp = get_answer_logprobs(model, ts.prompt, ts.answer, device)
        except torch.cuda.OutOfMemoryError:
            logger.warning("  OOM on {} sample {} [{}], skipping", role, ts.sample.id, ts.sample.domain)
            torch.cuda.empty_cache()
            continue
        t_lp = torch.load(t_lp_path, weights_only=True)
        sums = compute_kl(t_lp, m_lp)
        del t_lp, m_lp
        role_sums.append((ts.sample.domain, sums))

    unload(model)
    return role_sums


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_teacher-phase":
        _teacher_phase_main()
    else:
        main()
