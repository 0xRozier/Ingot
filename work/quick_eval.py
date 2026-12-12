#!/usr/bin/env python3
"""Quick KL evaluation on a single GPU. Memory-efficient: load teacher, cache logprobs
per token (reduced to top-k), then eval each student model."""
import sys
import json
import gc
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingot"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingot" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from loguru import logger


def load_samples(data_path: Path, n: int, max_seq: int):
    rows = []
    with open(data_path) as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            row = json.loads(line)
            tokens = row["prompt"][:max_seq]
            rows.append(torch.tensor([tokens]))
    return rows


def compute_kl_per_sample(teacher_logits_cpu, student_logits_cpu):
    """KL(teacher || student) averaged over tokens. Works on CPU float32."""
    t_lp = F.log_softmax(teacher_logits_cpu.float(), dim=-1)
    s_lp = F.log_softmax(student_logits_cpu.float(), dim=-1)
    t_p = t_lp.exp()
    kl = (t_p * (t_lp - s_lp)).sum(dim=-1)  # [1, seq]
    return kl.mean().item()


def get_logits_cpu(model, input_ids, device):
    """Forward pass, return logits on CPU."""
    with torch.no_grad():
        out = model(input_ids.to(device))
        return out.logits.cpu()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--challenger", type=Path, required=True)
    p.add_argument("--king", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--max-seq", type=int, default=256)
    a = p.parse_args()

    device = torch.device("cuda")
    samples = load_samples(a.data, a.samples, a.max_seq)
    logger.info("Loaded {n} samples, max_seq={m}", n=len(samples), m=a.max_seq)

    # Phase 1: Get teacher logits (one sample at a time, store on CPU)
    logger.info("Loading teacher...")
    from transformers import AutoModelForCausalLM
    teacher = AutoModelForCausalLM.from_pretrained(
        str(a.teacher), dtype=torch.bfloat16
    ).to(device).eval()

    teacher_logits = []  # list of [1, seq, vocab] tensors on CPU
    for i, ids in enumerate(samples):
        logits = get_logits_cpu(teacher, ids, device)
        teacher_logits.append(logits)
        logger.info("  Teacher sample {i}/{n}, shape={s}", i=i + 1, n=len(samples), s=list(logits.shape))

    del teacher
    torch.cuda.empty_cache()
    gc.collect()
    logger.info("Teacher done, GPU freed")

    # Check CPU memory usage for cached logits
    total_bytes = sum(t.numel() * t.element_size() for t in teacher_logits)
    logger.info("Teacher logits cached: {m:.1f} GB on CPU", m=total_bytes / 1e9)

    # Phase 2: Eval each student
    from miner.ternary.model import load_model

    for label, gguf_path in [("king", a.king), ("challenger", a.challenger)]:
        logger.info("Loading {l}: {p}", l=label, p=gguf_path)
        student = load_model(
            gguf_path, a.teacher, trainable=False, frozen_as="exact",
            compute_dtype=torch.bfloat16,
        )
        student.to(device).eval()

        kls = []
        for i, (ids, t_logits) in enumerate(zip(samples, teacher_logits)):
            s_logits = get_logits_cpu(student, ids, device)
            kl = compute_kl_per_sample(t_logits, s_logits)
            kls.append(kl)
            del s_logits

        avg_kl = sum(kls) / len(kls)
        logger.info(">>> {l}: avg KL = {kl:.5f} (over {n} samples)", l=label, kl=avg_kl, n=len(kls))

        del student
        torch.cuda.empty_cache()
        gc.collect()

    logger.info("Done!")


if __name__ == "__main__":
    main()
