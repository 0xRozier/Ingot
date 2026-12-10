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

import numpy as np
import torch
from loguru import logger
from safetensors.torch import save_file

from strategies.base import BaseStrategy, StrategyResult

GROUP = 128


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
        # Import ingot modules
        sys.path.insert(0, str(Path("ingot")))
        from src.common.gguf.reader import read_header
        from miner.ternary.model import fwht, signs_for, read_pq2, row_perm

        g = read_header(base_gguf)

        # Load teacher weights
        teacher_weights = self._load_teacher_weights(teacher_dir)

        delta: dict[str, torch.Tensor] = {}
        total_improved = 0
        total_groups = 0

        for tname, tinfo in g.tensors.items():
            if tinfo.ggml_type != 142:  # PQ2_0
                continue

            logger.info("Optimizing scales for {t}", t=tname)

            # Read current codes and scales
            codes, scales = read_pq2(base_gguf, g, tname)
            # codes: int8 [out, in], scales: fp16 [out, in/GROUP]

            # Get Hadamard rotation params
            block, signs = signs_for(g, tname)

            # Find corresponding teacher weight
            teacher_w = self._find_teacher_weight(tname, teacher_weights, g)
            if teacher_w is None:
                logger.debug("No teacher weight for {t}, skipping", t=tname)
                continue

            # Apply row permutation if needed
            from miner.ternary.model import small_map
            rp = row_perm(tname, self._get_text_config(teacher_dir))
            if rp is not None:
                teacher_w = teacher_w[rp]

            # Rotate teacher to Hadamard basis: w_rotated = fwht(w * signs, block)
            w_rotated = fwht(
                teacher_w.float() * signs.float(),
                block,
            )

            # Apply previous delta if provided
            if prev_delta is not None:
                codes, scales = self._apply_delta(prev_delta, tname, codes, scales)

            out_dim, in_dim = codes.shape
            n_groups = in_dim // GROUP
            new_scales = scales.clone()
            improved = 0

            for row in range(out_dim):
                for grp in range(n_groups):
                    start = grp * GROUP
                    end = start + GROUP
                    c = codes[row, start:end].float()
                    w = w_rotated[row, start:end]

                    # c^T @ c — number of non-zero codes in group
                    ctc = (c * c).sum()
                    if ctc < 1e-8:
                        # All codes are zero, scale doesn't matter
                        continue

                    # Optimal scale: s* = (c^T @ w) / (c^T @ c)
                    s_star = (c * w).sum() / ctc

                    # Compute improvement
                    old_s = scales[row, grp].float()
                    old_err = ((w - old_s * c) ** 2).sum().item()
                    new_err = ((w - s_star * c) ** 2).sum().item()

                    if new_err < old_err - 1e-12:
                        new_scales[row, grp] = s_star.half()
                        improved += 1

                    total_groups += 1

            total_improved += improved
            logger.info(
                "{t}: improved {n}/{total} groups",
                t=tname,
                n=improved,
                total=out_dim * n_groups,
            )

            # Store delta (codes unchanged, only scales updated)
            delta[f"{tname}:codes"] = codes
            delta[f"{tname}:scales"] = new_scales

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

    def _load_teacher_weights(self, teacher_dir: Path) -> dict[str, torch.Tensor]:
        """Load teacher BF16 weights from safetensors."""
        from safetensors.torch import load_file
        weights = {}
        for f in sorted(teacher_dir.glob("*.safetensors")):
            weights.update(load_file(str(f)))
        return weights

    def _find_teacher_weight(
        self, gguf_name: str, teacher_weights: dict[str, torch.Tensor], g: Any
    ) -> torch.Tensor | None:
        """Map a GGUF tensor name to its teacher weight."""
        # GGUF names like "blk.0.attn_qkv.weight" map to HF names
        # The mapping depends on the model architecture; we use the
        # name conventions from ingot's model.py
        # Simple heuristic: try direct match and common transforms
        for key, val in teacher_weights.items():
            # Normalize both names for matching
            if _normalize_name(gguf_name) in _normalize_name(key):
                return val
        return None

    def _get_text_config(self, teacher_dir: Path) -> Any:
        """Load text_config from teacher model."""
        import json
        cfg_path = teacher_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
            # Return as simple namespace for row_perm compatibility
            return _DictNamespace(cfg)
        return None

    def _apply_delta(
        self, delta_path: Path, tname: str, codes: torch.Tensor, scales: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Override codes/scales from a previous delta."""
        from safetensors.torch import load_file
        delta = load_file(str(delta_path))
        c_key = f"{tname}:codes"
        s_key = f"{tname}:scales"
        if c_key in delta:
            codes = delta[c_key]
        if s_key in delta:
            scales = delta[s_key]
        return codes, scales


class _DictNamespace:
    """Simple namespace wrapper for dict access via attributes."""
    def __init__(self, d: dict):
        self.__dict__.update(d)
    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__[name]
        except KeyError:
            raise AttributeError(name)


def _normalize_name(name: str) -> str:
    """Normalize tensor name for matching."""
    return name.lower().replace("model.", "").replace(".weight", "").replace("_", ".")
