"""
Layer-wise Knowledge Distillation Strategy — single-GPU, memory-efficient.

Matches hidden states of the student to the teacher at each layer boundary,
training groups of layers at a time rather than end-to-end. This avoids
the vanishing gradient problem of straight-through estimation across 32+ layers.

Memory-efficient: only the target group's layers are trainable (float32 latent +
scale); all other layers stay frozen in compact PQ2_0 representation (int8 codes +
fp16 scales). Fits on a single A100 80GB.

1. Load student frozen (compact ~9GB) + teacher BF16 (~19GB)
2. For each group of `layers_per_pass` layers:
   - Convert target PrismLinear modules to trainable (creates latent/scale params)
   - Forward teacher to get hidden states at group boundaries
   - Forward student through target layers only (teacher-forced input)
   - Loss = MSE(normalize(h_student), normalize(h_teacher)) at group output
   - Train codes + scales jointly
   - Convert back to frozen, store trained codes/scales
3. Build delta from all trained codes/scales and pack into GGUF
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from strategies.base import BaseStrategy, StrategyResult
from strategies.scale_optim import _ensure_ingot_paths


def _make_trainable(module) -> None:
    """Convert a frozen PrismLinear to trainable mode in-place."""
    module.trainable = True
    module.codes_fixed = False
    module.latent = nn.Parameter(module.codes.float())
    module.scale = nn.Parameter(module.scales.float())
    module.codes0 = nn.Parameter(module.codes.clone(), requires_grad=False)
    # Remove frozen buffers to free memory
    del module.codes
    del module.scales


def _make_frozen(module) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a trainable PrismLinear back to frozen, return (codes, scales)."""
    codes = module.current_codes()
    scales = module.scale.detach().abs().to(torch.float16)
    # Restore frozen buffers
    module.trainable = False
    module.register_buffer("codes", codes, persistent=True)
    module.register_buffer("scales", scales, persistent=True)
    # Remove trainable parameters
    del module.latent
    del module.scale
    del module.codes0
    return codes.cpu(), scales.cpu()


class LayerwiseKDStrategy(BaseStrategy):
    name = "layerwise_kd"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        strat_cfg = config.get("strategies", {}).get("layerwise_kd", {})
        self.layers_per_pass = strat_cfg.get("layers_per_pass", 4)
        self.lr_latent = strat_cfg.get("lr_latent", 0.02)
        self.lr_scale = strat_cfg.get("lr_scale", 1e-5)
        self.steps_per_pass = strat_cfg.get("steps_per_pass", 200)
        self.max_seq = strat_cfg.get("max_seq", 2048)
        self.warmup_steps = strat_cfg.get("warmup_steps", 20)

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
        _ensure_ingot_paths()
        from miner.ternary.model import PrismLinear, load_model, linear_map

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load student model — all frozen, compact representation (~9GB)
        logger.info("Loading student model (frozen, compact)")
        student = load_model(
            base_gguf,
            teacher_dir,
            trainable=False,
            frozen_as="exact",
            compute_dtype=torch.bfloat16,
        )
        student.to(device)
        student.eval()

        # Load teacher model (frozen, BF16, ~19GB)
        logger.info("Loading teacher model (BF16)")
        from transformers import AutoModelForCausalLM, AutoConfig
        teacher = AutoModelForCausalLM.from_pretrained(
            str(teacher_dir),
            torch_dtype=torch.bfloat16,
        ).to(device)
        teacher.eval()

        # Load training data
        from miner.ternary.train import load_rows
        rows, holdout = load_rows(str(data_path), self.max_seq, seed=42, rank=0, world=1, holdout=10)
        logger.info("Loaded {n} train rows, {h} holdout", n=len(rows), h=len(holdout))

        decoder_layers = student.model.layers
        n_layers = len(decoder_layers)
        text_config = AutoConfig.from_pretrained(teacher_dir)
        text_config = getattr(text_config, "text_config", text_config)

        # Build GGUF name → HF path mapping for delta construction
        hf_to_gguf = linear_map(list(text_config.layer_types))

        # Collect trained codes/scales for all layers
        trained_delta: dict[str, torch.Tensor] = {}
        total_flipped = 0

        # Process in groups
        for group_start in range(0, n_layers, self.layers_per_pass):
            group_end = min(group_start + self.layers_per_pass, n_layers)
            logger.info(
                "=== Training layers {s}-{e} of {n} ===",
                s=group_start, e=group_end - 1, n=n_layers,
            )

            # Convert target PrismLinear modules to trainable
            for i in range(group_start, group_end):
                for module in decoder_layers[i].modules():
                    if isinstance(module, PrismLinear):
                        _make_trainable(module)

            # Collect trainable parameters with separate LR for latent vs scale
            latent_params = []
            scale_params = []
            for i in range(group_start, group_end):
                for name, param in decoder_layers[i].named_parameters():
                    if not param.requires_grad:
                        continue
                    if "latent" in name:
                        latent_params.append(param)
                    elif "scale" in name:
                        scale_params.append(param)

            if not latent_params and not scale_params:
                logger.warning("No trainable params in layers {s}-{e}", s=group_start, e=group_end - 1)
                continue

            param_groups = []
            if latent_params:
                param_groups.append({"params": latent_params, "lr": self.lr_latent})
            if scale_params:
                param_groups.append({"params": scale_params, "lr": self.lr_scale})

            optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)

            # Compute position embeddings once (shared across steps)
            # We'll compute per-step since seq_len varies

            best_loss = float("inf")
            student.train()

            for step in range(self.steps_per_pass):
                row = rows[step % len(rows)]
                prompt = row["prompt"][:self.max_seq]
                answer = row.get("answer", [])
                input_ids = torch.tensor([prompt + answer], device=device)
                seq_len = input_ids.shape[1]

                # Warmup LR
                warm = min(1.0, (step + 1) / max(1, self.warmup_steps))
                for pg in optimizer.param_groups:
                    base_lr = self.lr_latent if pg is param_groups[0] and latent_params else self.lr_scale
                    pg["lr"] = base_lr * warm

                # Teacher forward — get hidden states at group boundaries
                with torch.no_grad():
                    teacher_out = teacher(
                        input_ids,
                        output_hidden_states=True,
                    )
                    # hidden_states[0] = embedding output
                    # hidden_states[i+1] = output of decoder layer i
                    h_teacher_in = teacher_out.hidden_states[group_start].detach()
                    h_teacher_out = teacher_out.hidden_states[group_end].detach()
                    del teacher_out
                    torch.cuda.empty_cache()

                # Compute position embeddings for the student layers
                position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
                with torch.no_grad():
                    cos, sin = student.model.rotary_emb(h_teacher_in, position_ids)
                position_embeddings = (cos, sin)

                # Forward student through target layers only
                h_student = h_teacher_in.clone().requires_grad_(True)
                for i in range(group_start, group_end):
                    layer_out = decoder_layers[i](
                        h_student,
                        position_embeddings=position_embeddings,
                    )
                    h_student = layer_out[0] if isinstance(layer_out, tuple) else layer_out

                # Loss: MSE on normalized hidden states
                h_s_norm = F.normalize(h_student.float(), dim=-1)
                h_t_norm = F.normalize(h_teacher_out.float(), dim=-1)
                loss = F.mse_loss(h_s_norm, h_t_norm)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for pg in param_groups for p in pg["params"]], 1.0
                )
                optimizer.step()

                loss_val = loss.item()
                if loss_val < best_loss:
                    best_loss = loss_val

                if step % 50 == 0 or step == self.steps_per_pass - 1:
                    flipped = sum(
                        m.flipped()
                        for i in range(group_start, group_end)
                        for m in decoder_layers[i].modules()
                        if hasattr(m, "flipped")
                    )
                    logger.info(
                        "  step {s}/{t}: loss={l:.6f}, best={b:.6f}, flipped={f}",
                        s=step, t=self.steps_per_pass,
                        l=loss_val, b=best_loss, f=flipped,
                    )

                del h_student, h_teacher_in, h_teacher_out, loss
                torch.cuda.empty_cache()

            # Count flipped codes and convert back to frozen
            group_flipped = 0
            for i in range(group_start, group_end):
                for name, module in decoder_layers[i].named_modules():
                    if isinstance(module, PrismLinear) and module.trainable:
                        group_flipped += module.flipped()
                        codes, scales = _make_frozen(module)
                        # Find the gguf name for this module
                        full_path = f"model.layers.{i}.{name}" if name else f"model.layers.{i}"
                        for hf_path, gname in hf_to_gguf.items():
                            if hf_path == full_path:
                                trained_delta[f"{gname}:codes"] = codes
                                trained_delta[f"{gname}:scales"] = scales
                                break

            total_flipped += group_flipped
            logger.info(
                "Layers {s}-{e}: {f} codes flipped, best_loss={b:.6f}",
                s=group_start, e=group_end - 1, f=group_flipped, b=best_loss,
            )

            # Free optimizer state
            del optimizer, latent_params, scale_params, param_groups
            gc.collect()
            torch.cuda.empty_cache()

        student.eval()

        # Save delta
        from safetensors.torch import save_file
        out_path = work_dir / "delta_layerwise_kd.safetensors"
        save_file(trained_delta, str(out_path))

        logger.info(
            "Layerwise KD complete: {f} codes flipped, {t} tensors in delta",
            f=total_flipped, t=len([k for k in trained_delta if k.endswith(":codes")]),
        )

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            codes_flipped=total_flipped,
        )
