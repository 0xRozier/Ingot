"""
Evaluator Agent — validates candidate models before submission.

1. Runs ``ingot check-model`` for format validation
2. Runs smoke test with 50+ samples to estimate KL
3. Approves submission if KL < king_kl * (1 - margin * 1.05)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from db.store import Store


class EvaluatorAgent(BaseAgent):
    name = "evaluator"
    interval_s = 30

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        self.bus.subscribe("training_complete", self._on_training_complete)
        self._pending_evals: list[dict] = []
        target = config.get("target", {})
        self._family = target.get("family", "qwen35_9b")
        self._quant = target.get("quant", "q2")
        sub_cfg = config.get("submission", {})
        self._safety_margin = sub_cfg.get("safety_margin", 0.05)
        self._min_smoke_samples = sub_cfg.get("min_smoke_samples", 50)
        paths = config.get("paths", {})
        self._ingot_repo = Path(paths.get("ingot_repo", "ingot"))

    async def _on_training_complete(self, event: Event) -> None:
        if not event.data.get("success", True):
            logger.info("Skipping eval for failed training")
            return

        output_path = event.data.get("output_path")
        if not output_path:
            return

        self._pending_evals.append({
            "experiment_id": event.data.get("experiment_id"),
            "output_path": output_path,
            "delta_path": event.data.get("delta_path"),
        })

    async def run_once(self) -> None:
        if not self._pending_evals:
            return

        job = self._pending_evals.pop(0)
        output_path = job["output_path"]
        exp_id = job.get("experiment_id")

        logger.info("Evaluating model: {p}", p=output_path)

        # Step 1: check-model format validation
        ok, msg = self._check_model(output_path)
        if not ok:
            logger.error("check-model failed: {m}", m=msg)
            if exp_id:
                self.store.update_experiment(exp_id, status="failed")
            return

        # Step 2: smoke test KL estimation
        smoke_kl = self._smoke_test(output_path)
        if smoke_kl is None:
            logger.error("Smoke test failed")
            if exp_id:
                self.store.update_experiment(exp_id, status="failed")
            return

        # Update experiment with smoke KL
        if exp_id:
            self.store.update_experiment(exp_id, smoke_kl=smoke_kl)

        # Step 3: Decide whether to submit
        king = self.store.latest_king()
        if king is None:
            logger.warning("No king in DB, cannot evaluate submission threshold")
            return

        # Required: beat king by 3%. Our target: beat by (3% + safety_margin)
        kl_margin = 0.03  # subnet requirement
        threshold = king.king_kl * (1 - (kl_margin + self._safety_margin))

        if smoke_kl < threshold:
            logger.info(
                "Model qualifies! smoke_kl={s:.4f} < threshold={t:.4f} (king={k:.4f})",
                s=smoke_kl, t=threshold, k=king.king_kl,
            )
            self.emit(
                "submit_ready",
                experiment_id=exp_id,
                model_path=output_path,
                smoke_kl=smoke_kl,
                king_kl=king.king_kl,
            )
        else:
            logger.info(
                "Model does NOT qualify: smoke_kl={s:.4f} >= threshold={t:.4f}",
                s=smoke_kl, t=threshold,
            )

    def _check_model(self, model_path: str) -> tuple[bool, str]:
        """Run ingot check-model validation."""
        try:
            sys.path.insert(0, str(self._ingot_repo.resolve()))
            from miner.cli import check_model
            error = check_model(model_path, self._family, self._quant)
            if error is None:
                logger.info("check-model passed for {p}", p=model_path)
                return True, ""
            return False, error
        except Exception as e:
            logger.exception("check-model error")
            return False, str(e)

    def _smoke_test(self, model_path: str) -> float | None:
        """Run KL smoke test on eval data drawn from the upstream corpus."""
        try:
            sys.path.insert(0, str(self._ingot_repo.resolve()))
            from miner.ternary.model import load_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            import torch.nn.functional as F

            # Find the GGUF
            gguf_path = Path(model_path)
            if gguf_path.is_dir():
                gguf_files = sorted(gguf_path.glob("*.gguf"))
                if not gguf_files:
                    logger.error("No GGUF found in {p}", p=gguf_path)
                    return None
                gguf_path = gguf_files[0]

            teacher_dir = self._find_teacher_dir()
            if teacher_dir is None:
                logger.error("Teacher dir not found for smoke test")
                return None

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Load student via upstream loader (handles Hadamard, row perms, etc.)
            student = load_model(gguf_path, teacher_dir, trainable=False, compute_dtype=torch.bfloat16)
            student = student.to(device).eval()

            # Load teacher
            teacher = AutoModelForCausalLM.from_pretrained(
                str(teacher_dir), torch_dtype=torch.bfloat16, device_map="auto"
            )
            teacher.eval()
            tokenizer = AutoTokenizer.from_pretrained(str(teacher_dir))

            # Try to load real eval data; fall back to synthetic prompts
            data_dir = Path(self.config.get("paths", {}).get("data_dir", "data"))
            data_files = sorted(data_dir.glob("teacher_data_*.jsonl")) + sorted(data_dir.glob("*.jsonl"))
            rows: list[dict] = []
            if data_files:
                import json
                with open(data_files[0]) as f:
                    for i, line in enumerate(f):
                        if i >= self._min_smoke_samples:
                            break
                        rows.append(json.loads(line))

            total_kl = 0.0
            n_tokens = 0

            with torch.no_grad():
                if rows:
                    # Evaluate on real data (prompt token IDs from the corpus)
                    for row in rows:
                        prompt_ids = row.get("prompt", [])
                        if len(prompt_ids) < 4:
                            continue
                        # Truncate to reasonable length for smoke test
                        prompt_ids = prompt_ids[:2048]
                        tokens = torch.tensor([prompt_ids], device=device)

                        t_logits = teacher(tokens).logits
                        s_logits = student(tokens).logits

                        log_t = F.log_softmax(t_logits.float(), dim=-1)
                        log_s = F.log_softmax(s_logits.float(), dim=-1)
                        kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1).sum()

                        total_kl += kl.item()
                        n_tokens += tokens.shape[1]
                else:
                    # Fallback: synthetic prompts
                    prompts = [
                        "The capital of France is",
                        "In quantum mechanics, the uncertainty principle states that",
                        "To implement a binary search tree in Python,",
                        "The mitochondria is the powerhouse of the",
                        "According to the second law of thermodynamics,",
                    ]
                    for prompt in prompts:
                        tokens = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
                        if tokens.shape[1] < 2:
                            continue
                        t_logits = teacher(tokens).logits
                        s_logits = student(tokens).logits
                        log_t = F.log_softmax(t_logits.float(), dim=-1)
                        log_s = F.log_softmax(s_logits.float(), dim=-1)
                        kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1).sum()
                        total_kl += kl.item()
                        n_tokens += tokens.shape[1]

            del student, teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            mean_kl = total_kl / max(n_tokens, 1)
            logger.info("Smoke test KL: {kl:.6f} ({n} tokens)", kl=mean_kl, n=n_tokens)
            return mean_kl

        except Exception:
            logger.exception("Smoke test failed")
            return None

    def _find_teacher_dir(self) -> Path | None:
        paths = self.config.get("paths", {})
        models_dir = Path(paths.get("models_dir", "models"))
        candidates = [
            models_dir / "teacher",
            models_dir / "Qwen3.5-9B",
        ]
        for c in candidates:
            if c.exists() and any(c.glob("*.safetensors")):
                return c
        return None
