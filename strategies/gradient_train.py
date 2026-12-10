"""
Gradient Training Strategy — improved version of upstream miner.ternary.train.

Fixes known problems with the upstream training loop:
1. Flip regularization: loss += lambda * ||latent - codes_initial||²
2. Conservative LR with warm-up and cosine decay
3. Two-phase training: scales only first, then codes + scales
4. Per-layer LR: deeper layers get lower LR
5. Checkpoint + rollback if held-out KL degrades
6. Multiple data draws for better coverage
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger

from strategies.base import BaseStrategy, StrategyResult
from strategies.scale_optim import _ingot_path


class GradientTrainStrategy(BaseStrategy):
    name = "gradient_train"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        strat_cfg = config.get("strategies", {}).get("gradient_train", {})
        self.warmup_lr = strat_cfg.get("warmup_lr", 0.001)
        self.peak_lr = strat_cfg.get("peak_lr", 0.01)
        self.warmup_steps = strat_cfg.get("warmup_steps", 100)
        self.total_steps = strat_cfg.get("total_steps", 400)
        self.flip_reg_lambda = strat_cfg.get("flip_reg_lambda", 0.01)
        self.scales_only_steps = strat_cfg.get("scales_only_steps", 20)
        self.checkpoint_every = strat_cfg.get("checkpoint_every", 50)
        self.num_draws = strat_cfg.get("num_draws", 5)
        self.max_seq = strat_cfg.get("max_seq", 6144)
        self.grad_accum = strat_cfg.get("grad_accum", 4)
        self.clip_norm = strat_cfg.get("clip_norm", 1.0)

    async def run(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path | None = None,
        prev_delta: Path | None = None,
        work_dir: Path | None = None,
    ) -> StrategyResult:
        work_dir = work_dir or Path("work/gradient_train")
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        if data_path is None:
            return StrategyResult(success=False, error="data_path required for gradient training")

        try:
            result = self._train(base_gguf, teacher_dir, data_path, prev_delta, work_dir)
            result.gpu_hours = (time.monotonic() - t0) / 3600
            return result
        except Exception as e:
            logger.exception("Gradient training failed")
            return StrategyResult(success=False, error=str(e))

    def _train(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path,
        prev_delta: Path | None,
        work_dir: Path,
    ) -> StrategyResult:
        sys.path.insert(0, _ingot_path())
        from miner.ternary.model import load_model
        from miner.ternary.train import load_rows, chunked_kl, export
        from miner.ternary.pack import delta_from_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

        # Load student
        logger.info("Loading student model (trainable)")
        student = load_model(
            base_gguf,
            teacher_dir,
            trainable=True,
            compute_dtype=torch.bfloat16,
        )

        # Load teacher
        logger.info("Loading teacher model")
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(
            str(teacher_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        teacher.eval()

        # Load data (multiple draws merged)
        all_rows = []
        holdout_rows = []
        for seed in range(self.num_draws):
            rows, hold = load_rows(str(data_path), self.max_seq, seed=seed, rank=0, world=1, holdout=10)
            all_rows.extend(rows)
            if seed == 0:
                holdout_rows = hold  # holdout from first draw only

        logger.info("Loaded {n} train rows from {d} draws, {h} holdout",
                     n=len(all_rows), d=self.num_draws, h=len(holdout_rows))

        # Build parameter groups with per-layer LR
        param_groups = self._build_param_groups(student)

        optimizer = torch.optim.AdamW(param_groups)

        # Phase tracking
        best_holdout_kl = float("inf")
        best_checkpoint: dict | None = None

        for step in range(self.total_steps):
            # Phase 1: scales only
            if step < self.scales_only_steps:
                self._set_trainable(student, scales_only=True)
            elif step == self.scales_only_steps:
                self._set_trainable(student, scales_only=False)
                logger.info("Phase 2: training codes + scales")

            # Learning rate schedule
            lr = self._get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * pg.get("lr_mult", 1.0)

            # Gradient accumulation
            optimizer.zero_grad()
            total_kl = 0.0

            for acc_step in range(self.grad_accum):
                row_idx = (step * self.grad_accum + acc_step) % len(all_rows)
                row = all_rows[row_idx]
                input_ids = torch.tensor([row["prompt"][:self.max_seq]], device=device)
                answer_ids = torch.tensor([row["answer"]], device=device) if "answer" in row else None

                # Teacher forward
                with torch.no_grad():
                    t_out = teacher(input_ids)
                    h_teacher = t_out.logits

                # Student forward
                s_out = student(input_ids)
                h_student = s_out.logits

                # KL loss (teacher || student)
                log_t = F.log_softmax(h_teacher.float(), dim=-1)
                log_s = F.log_softmax(h_student.float(), dim=-1)
                p_t = log_t.exp()
                kl = (p_t * (log_t - log_s)).sum(dim=-1).mean()

                # Flip regularization
                reg = self._flip_regularization(student)
                loss = (kl + self.flip_reg_lambda * reg) / self.grad_accum

                loss.backward()
                total_kl += kl.item() / self.grad_accum

            torch.nn.utils.clip_grad_norm_(
                [p for pg in param_groups for p in pg["params"]], self.clip_norm
            )
            optimizer.step()

            # Logging
            if step % 10 == 0:
                flipped = self._count_flipped(student)
                logger.info(
                    "step {s}/{t}: kl={kl:.4f}, lr={lr:.6f}, flipped={f}",
                    s=step, t=self.total_steps,
                    kl=total_kl, lr=lr, f=flipped,
                )

            # Checkpoint + rollback
            if step > 0 and step % self.checkpoint_every == 0:
                holdout_kl = self._eval_holdout(student, teacher, holdout_rows, device)
                logger.info("Holdout KL at step {s}: {kl:.4f}", s=step, kl=holdout_kl)

                if holdout_kl < best_holdout_kl:
                    best_holdout_kl = holdout_kl
                    best_checkpoint = {
                        name: p.data.clone()
                        for name, p in student.named_parameters()
                        if p.requires_grad
                    }
                    logger.info("New best holdout KL: {kl:.4f}", kl=best_holdout_kl)
                else:
                    # Rollback to best checkpoint
                    if best_checkpoint is not None:
                        logger.warning(
                            "Holdout KL degraded ({kl:.4f} > {best:.4f}), rolling back",
                            kl=holdout_kl, best=best_holdout_kl,
                        )
                        for name, p in student.named_parameters():
                            if p.requires_grad and name in best_checkpoint:
                                p.data.copy_(best_checkpoint[name])

        # Restore best checkpoint
        if best_checkpoint is not None:
            for name, p in student.named_parameters():
                if p.requires_grad and name in best_checkpoint:
                    p.data.copy_(best_checkpoint[name])

        # Extract and save delta
        delta = delta_from_model(student)
        from safetensors.torch import save_file
        out_path = work_dir / "delta_gradient_train.safetensors"
        save_file(delta, str(out_path))

        total_flipped = self._count_flipped(student)
        logger.info(
            "Gradient training complete: best_holdout_kl={kl:.4f}, flipped={f}",
            kl=best_holdout_kl, f=total_flipped,
        )

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            holdout_kl=best_holdout_kl,
            codes_flipped=total_flipped,
        )

    def _get_lr(self, step: int) -> float:
        """Warm-up then cosine decay schedule."""
        if step < self.warmup_steps:
            # Linear warm-up
            return self.warmup_lr + (self.peak_lr - self.warmup_lr) * step / self.warmup_steps
        # Cosine decay
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return self.warmup_lr + 0.5 * (self.peak_lr - self.warmup_lr) * (1 + math.cos(math.pi * progress))

    def _build_param_groups(self, model: torch.nn.Module) -> list[dict]:
        """Build optimizer param groups with per-layer LR multipliers."""
        groups: dict[str, dict] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Extract layer index
            lr_mult = 1.0
            for part in name.split("."):
                if part.isdigit():
                    layer_idx = int(part)
                    # Deeper layers get lower LR (layer 0 = 1.0, last = 0.3)
                    max_layer = 64  # approximate
                    lr_mult = 1.0 - 0.7 * (layer_idx / max_layer)
                    break

            key = f"mult_{lr_mult:.2f}"
            if key not in groups:
                groups[key] = {"params": [], "lr_mult": lr_mult}
            groups[key]["params"].append(param)

        return list(groups.values()) if groups else [{"params": list(model.parameters()), "lr_mult": 1.0}]

    def _set_trainable(self, model: torch.nn.Module, scales_only: bool) -> None:
        """Toggle between scales-only and full training."""
        for name, param in model.named_parameters():
            if scales_only:
                param.requires_grad = "scale" in name
            else:
                param.requires_grad = "latent" in name or "scale" in name

    def _flip_regularization(self, model: torch.nn.Module) -> torch.Tensor:
        """Penalize code deviations from initial: ||latent - codes_initial||²."""
        reg = torch.tensor(0.0, device=next(model.parameters()).device)
        for module in model.modules():
            if hasattr(module, "latent") and hasattr(module, "codes0"):
                diff = module.latent - module.codes0.float()
                reg = reg + (diff ** 2).sum()
        return reg

    def _count_flipped(self, model: torch.nn.Module) -> int:
        total = 0
        for module in model.modules():
            if hasattr(module, "flipped"):
                total += module.flipped()
        return total

    def _eval_holdout(
        self,
        student: torch.nn.Module,
        teacher: torch.nn.Module,
        holdout_rows: list[dict],
        device: torch.device,
    ) -> float:
        """Evaluate KL on held-out data."""
        student.eval()
        total_kl = 0.0
        n = 0
        with torch.no_grad():
            for row in holdout_rows[:10]:
                input_ids = torch.tensor([row["prompt"][:self.max_seq]], device=device)
                t_out = teacher(input_ids)
                s_out = student(input_ids)
                log_t = F.log_softmax(t_out.logits.float(), dim=-1)
                log_s = F.log_softmax(s_out.logits.float(), dim=-1)
                kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1).mean()
                total_kl += kl.item()
                n += 1
        student.train()
        return total_kl / max(n, 1)
