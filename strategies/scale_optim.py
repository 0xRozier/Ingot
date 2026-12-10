"""
Scale Optimization Strategy — analytical, zero-training.

For each group of 128 fixed codes c, finds the optimal scale s* that
minimizes ||w_teacher_rotated - s * c||².

Solution: s* = (c^T @ w_rotated) / (c^T @ c) — closed form.

The teacher weights must be in the Hadamard-rotated basis:
    w_rotated = fwht(w_teacher * signs, block)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from safetensors.torch import save_file, load_file

from strategies.base import BaseStrategy, StrategyResult

GROUP = 128


def _ingot_path() -> str:
    return str(Path(__file__).resolve().parent.parent / "ingot")


def _ingot_src_path() -> str:
    return str(Path(__file__).resolve().parent.parent / "ingot" / "src")


def _ensure_ingot_paths() -> None:
    """Add both ingot/ and ingot/src/ to sys.path (idempotent)."""
    for p in (_ingot_path(), _ingot_src_path()):
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_text_config(teacher_dir: Path):
    """Load text_config via AutoConfig — needed for linear_map/row_perm."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(teacher_dir)
    return getattr(cfg, "text_config", cfg)


def _build_gguf_to_hf(text_config) -> dict[str, str]:
    """Build reversed map: gguf_tensor_name → hf_module_path (for folded linears only)."""
    _ensure_ingot_paths()
    from miner.ternary.model import linear_map
    hf_to_gguf = linear_map(list(text_config.layer_types))
    return {gname: hf_path for hf_path, gname in hf_to_gguf.items()}


def _load_teacher_weights(teacher_dir: Path) -> dict[str, torch.Tensor]:
    """Load all teacher BF16 weights from safetensors files."""
    weights: dict[str, torch.Tensor] = {}
    for f in sorted(teacher_dir.glob("*.safetensors")):
        weights.update(load_file(str(f)))
    return weights


class ScaleOptimStrategy(BaseStrategy):
    name = "scale_optim"

    async def run(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path | None = None,
        prev_delta: Path | None = None,
        work_dir: Path | None = None,
    ) -> StrategyResult:
        work_dir = work_dir or Path("work/scale_optim")
        work_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        try:
            result = self._optimize(base_gguf, teacher_dir, prev_delta, work_dir)
            elapsed = time.monotonic() - t0
            result.gpu_hours = elapsed / 3600
            return result
        except Exception as e:
            logger.exception("Scale optimization failed")
            return StrategyResult(success=False, error=str(e))

    def _optimize(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        prev_delta: Path | None,
        work_dir: Path,
    ) -> StrategyResult:
        _ensure_ingot_paths()
        from miner.ternary.model import fwht, signs_for, read_pq2, row_perm
        from src.common.gguf.reader import read_header

        g = read_header(base_gguf)
        text_config = _load_text_config(teacher_dir)
        gguf_to_hf = _build_gguf_to_hf(text_config)
        teacher_weights = _load_teacher_weights(teacher_dir)

        # Load previous delta once if provided
        prev_delta_data: dict[str, torch.Tensor] | None = None
        if prev_delta is not None:
            prev_delta_data = load_file(str(prev_delta))

        delta: dict[str, torch.Tensor] = {}
        total_improved = 0
        total_groups = 0

        for gname, hf_path in gguf_to_hf.items():
            if gname not in g.tensors:
                continue
            tinfo = g.tensors[gname]
            if tinfo.ggml_type != 142:  # PQ2_0
                continue

            # Find the matching teacher weight:
            # hf_path is like "model.layers.0.self_attn.q_proj" for a linear —
            # the teacher stores it as "model.layers.0.self_attn.q_proj.weight"
            teacher_key = hf_path + ".weight"
            if teacher_key not in teacher_weights:
                # lm_head has no ".weight" suffix in some models
                teacher_key = hf_path
            if teacher_key not in teacher_weights:
                logger.warning("Teacher weight not found for {g} (HF: {h})", g=gname, h=hf_path)
                continue

            teacher_w = teacher_weights[teacher_key]
            logger.info("Optimizing {g} ← {h} {s}", g=gname, h=teacher_key, s=list(teacher_w.shape))

            # Read current codes and scales from GGUF
            codes, scales = read_pq2(base_gguf, g, gname)

            # Apply row permutation (gguf tiled order → HF grouped order)
            rp = row_perm(gname, text_config)
            if rp is not None:
                codes = codes[rp]
                scales = scales[rp]

            # Apply previous delta if provided (delta keys use gguf names in HF row order)
            if prev_delta_data is not None:
                c_key = f"{gname}:codes"
                s_key = f"{gname}:scales"
                if c_key in prev_delta_data:
                    codes = prev_delta_data[c_key]
                if s_key in prev_delta_data:
                    scales = prev_delta_data[s_key]

            # Get Hadamard rotation params
            block, signs = signs_for(g, gname)

            # Rotate teacher to Hadamard basis: w_rotated = fwht(w_teacher * signs, block)
            w_rotated = fwht(teacher_w.float() * signs.float(), block)

            out_dim, in_dim = codes.shape
            n_groups = in_dim // GROUP
            new_scales = scales.clone()
            improved = 0

            # Vectorized per-row optimization
            codes_f = codes.float()  # [out, in]
            for row in range(out_dim):
                c_row = codes_f[row]  # [in]
                w_row = w_rotated[row]  # [in]

                # Reshape to [n_groups, GROUP]
                c_groups = c_row.reshape(n_groups, GROUP)
                w_groups = w_row.reshape(n_groups, GROUP)

                # c^T @ c per group
                ctc = (c_groups * c_groups).sum(dim=1)  # [n_groups]
                # c^T @ w per group
                ctw = (c_groups * w_groups).sum(dim=1)  # [n_groups]

                # Optimal scale: s* = ctw / ctc (where ctc > 0)
                nonzero = ctc > 1e-8
                s_star = torch.zeros(n_groups)
                s_star[nonzero] = ctw[nonzero] / ctc[nonzero]

                # Old scales for comparison
                old_s = scales[row].float()  # [n_groups]

                # Compute errors: ||w - s*c||² per group
                old_err = ((w_groups - old_s.unsqueeze(1) * c_groups) ** 2).sum(dim=1)
                new_err = ((w_groups - s_star.unsqueeze(1) * c_groups) ** 2).sum(dim=1)

                # Update where improved
                better = nonzero & (new_err < old_err - 1e-12)
                new_scales[row, better] = s_star[better].half()
                improved += better.sum().item()
                total_groups += n_groups

            total_improved += improved
            logger.info(
                "{g}: improved {n}/{total} groups",
                g=gname,
                n=improved,
                total=out_dim * n_groups,
            )

            # Store delta (codes unchanged, only scales updated; both in HF row order)
            delta[f"{gname}:codes"] = codes
            delta[f"{gname}:scales"] = new_scales

        # Save delta
        out_path = work_dir / "delta_scale_optim.safetensors"
        save_file(delta, str(out_path))

        logger.info(
            "Scale optimization: {improved}/{total} groups improved",
            improved=total_improved,
            total=total_groups,
        )

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            codes_flipped=0,  # codes unchanged
            metadata={"groups_improved": total_improved, "total_groups": total_groups},
        )
