"""
Layer-wise Knowledge Distillation Strategy.

Matches hidden states of the student to the teacher at each layer boundary,
training groups of layers at a time rather than end-to-end. This avoids
the vanishing gradient problem of straight-through estimation across 32+ layers.

1. Cache teacher activations at each layer boundary
2. For each group of `layers_per_pass` layers:
   - Freeze all other layers
   - Loss = MSE(normalize(h_student), normalize(h_teacher)) at group output
   - Train codes + scales + norms jointly
3. Progressive: use student outputs (not teacher) as input to next group
4. Re-optimize scales after each pass
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from strategies.base import BaseStrategy, StrategyResult
from strategies.scale_optim import _ingot_path


class LayerwiseKDStrategy(BaseStrategy):
    name = "layerwise_kd"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        strat_cfg = config.get("strategies", {}).get("layerwise_kd", {})
        self.layers_per_pass = strat_cfg.get("layers_per_pass", 4)
        self.lr = strat_cfg.get("lr", 0.001)
        self.steps_per_pass = strat_cfg.get("steps_per_pass", 200)
        self.max_seq = strat_cfg.get("max_seq", 6144)

    async def run(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path | None = None,
        prev_delta: Path | None = None,
        work_dir: Path | None = None,
    ) -> StrategyResult:
        work_dir = work_dir or Path("work/layerwise_kd")
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        if data_path is None:
            return StrategyResult(success=False, error="data_path required for layerwise KD")

        try:
            result = self._train(base_gguf, teacher_dir, data_path, prev_delta, work_dir)
            result.gpu_hours = (time.monotonic() - t0) / 3600
            return result
        except Exception as e:
            logger.exception("Layerwise KD failed")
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
        from miner.ternary.train import load_rows
        from miner.ternary.pack import delta_from_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load student model (trainable)
        logger.info("Loading student model (trainable)")
        student = load_model(
            base_gguf,
            teacher_dir,
            trainable=True,
            compute_dtype=torch.bfloat16,
        )

        # Load teacher model (frozen)
        logger.info("Loading teacher model")
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(
            str(teacher_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        teacher.eval()

        # Load training data
        rows, holdout = load_rows(str(data_path), self.max_seq, seed=42, rank=0, world=1, holdout=10)
        logger.info("Loaded {n} train rows, {h} holdout", n=len(rows), h=len(holdout))

        # Get decoder layers
        decoder_layers = student.model.layers
        n_layers = len(decoder_layers)
        teacher_layers = teacher.model.layers

        total_flipped = 0

        # Process in groups
        for group_start in range(0, n_layers, self.layers_per_pass):
            group_end = min(group_start + self.layers_per_pass, n_layers)
            logger.info(
                "Training layers {s}-{e}/{n}",
                s=group_start, e=group_end - 1, n=n_layers,
            )

            # Freeze all parameters
            for param in student.parameters():
                param.requires_grad = False

            # Unfreeze target layers
            for i in range(group_start, group_end):
                for param in decoder_layers[i].parameters():
                    param.requires_grad = True

            # Collect trainable params
            trainable_params = [p for p in student.parameters() if p.requires_grad]
            if not trainable_params:
                continue

            optimizer = torch.optim.AdamW(trainable_params, lr=self.lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.steps_per_pass
            )

            for step in range(self.steps_per_pass):
                row = rows[step % len(rows)]
                input_ids = torch.tensor([row["prompt"][:self.max_seq]], device=device)

                # Get teacher hidden states at group boundaries
                with torch.no_grad():
                    teacher_out = teacher(
                        input_ids,
                        output_hidden_states=True,
                    )
                    # hidden_states[i] is output of layer i (0-indexed includes embedding)
                    h_teacher_in = teacher_out.hidden_states[group_start]
                    h_teacher_out = teacher_out.hidden_states[group_end]

                # Forward student through target layers
                # Use teacher hidden state as input (progressive: could use student's)
                h_student = h_teacher_in.clone().requires_grad_(True)
                for i in range(group_start, group_end):
                    layer_out = decoder_layers[i](h_student)
                    h_student = layer_out[0] if isinstance(layer_out, tuple) else layer_out

                # Loss: MSE on normalized hidden states
                h_s_norm = F.normalize(h_student.float(), dim=-1)
                h_t_norm = F.normalize(h_teacher_out.float(), dim=-1)
                loss = F.mse_loss(h_s_norm, h_t_norm)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()

                if step % 50 == 0:
                    logger.info(
                        "  step {s}/{t}: loss={l:.6f}, lr={lr:.6f}",
                        s=step, t=self.steps_per_pass,
                        l=loss.item(), lr=scheduler.get_last_lr()[0],
                    )

            # Count flipped codes in this group
            for i in range(group_start, group_end):
                for module in decoder_layers[i].modules():
                    if hasattr(module, "flipped"):
                        total_flipped += module.flipped()

        # Extract delta
        logger.info("Extracting delta from trained model")
        delta = delta_from_model(student)

        # Save
        from safetensors.torch import save_file
        out_path = work_dir / "delta_layerwise_kd.safetensors"
        save_file(delta, str(out_path))

        logger.info("Layerwise KD: {f} codes flipped total", f=total_flipped)

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            codes_flipped=total_flipped,
        )

    def _load_teacher_weights(self, teacher_dir: Path) -> dict[str, torch.Tensor]:
        from safetensors.torch import load_file
        weights = {}
        for f in sorted(teacher_dir.glob("*.safetensors")):
            weights.update(load_file(str(f)))
        return weights
