"""
Scale Optimization Strategy — analytical, zero-training.

For each group of 128 fixed codes c, finds the optimal scale s* that
minimizes ||w_teacher_rotated - s * c||².

Solution: s* = (c^T @ w_rotated) / (c^T @ c) — closed form.

The teacher weights must be in the Hadamard-rotated basis:
    w_rotated = fwht(w_teacher * signs, block)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from safetensors import safe_open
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


class _LazyTeacherWeights:
    """Lazy-loading wrapper: loads only one tensor at a time to save RAM.

    Uses the safetensors index to find which shard file contains each tensor,
    then loads only that tensor via safe_open (memory-mapped).
    """

    def __init__(self, teacher_dir: Path) -> None:
        self._dir = teacher_dir
        self._index: dict[str, str] = {}  # tensor_name → shard_filename
        idx_path = teacher_dir / "model.safetensors.index.json"
        if idx_path.exists():
            with open(idx_path) as f:
                self._index = json.load(f).get("weight_map", {})
        else:
            # Single-file model — enumerate all tensors
            for sf in sorted(teacher_dir.glob("*.safetensors")):
                with safe_open(str(sf), framework="pt") as f:
                    for k in f.keys():
                        self._index[k] = sf.name

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def __getitem__(self, key: str) -> torch.Tensor:
        if key not in self._index:
            raise KeyError(key)
        shard = self._dir / self._index[key]
        with safe_open(str(shard), framework="pt") as f:
            return f.get_tensor(key)


def _load_teacher_weights(teacher_dir: Path) -> _LazyTeacherWeights:
    """Return a lazy-loading dict-like for teacher weights (loads one tensor at a time)."""
    return _LazyTeacherWeights(teacher_dir)


def _resolve_teacher_key(hf_path: str, teacher_weights: _LazyTeacherWeights) -> str | None:
    """Find the teacher weight key matching an HF module path.

    linear_map() returns paths like "model.layers.0.mlp.gate_proj"
    but some teachers store them as "model.language_model.layers.0.mlp.gate_proj.weight".
    Try multiple variants.
    """
    candidates = [
        hf_path + ".weight",
        hf_path,
    ]
    # Also try with "model.language_model." prefix for wrapped models
    if hf_path.startswith("model.layers."):
        alt = "model.language_model." + hf_path[len("model."):]
        candidates.append(alt + ".weight")
        candidates.append(alt)

    for key in candidates:
        if key in teacher_weights:
            return key
    return None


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

    # Process row-chunks of this size to bound memory (~128MB float32 per chunk)
    ROW_CHUNK = 8192

    def _optimize(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        prev_delta: Path | None,
        work_dir: Path,
    ) -> StrategyResult:
        import gc

        _ensure_ingot_paths()
        from miner.ternary.model import fwht, signs_for, read_pq2, row_perm
        from common.gguf.reader import read_header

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

            # Find the matching teacher weight
            teacher_key = _resolve_teacher_key(hf_path, teacher_weights)
            if teacher_key is None:
                logger.warning("Teacher weight not found for {g} (HF: {h})", g=gname, h=hf_path)
                continue

            # Load this one teacher tensor (lazy — only reads from shard)
            teacher_w = teacher_weights[teacher_key]
            logger.info("Optimizing {g} ← {h} {s}", g=gname, h=teacher_key, s=list(teacher_w.shape))

            # Read current codes and scales from GGUF
            codes, scales = read_pq2(base_gguf, g, gname)

            # Apply row permutation (gguf tiled order → HF grouped order)
            rp = row_perm(gname, text_config)
            if rp is not None:
                codes = codes[rp]
                scales = scales[rp]

            # Apply previous delta if provided
            if prev_delta_data is not None:
                c_key = f"{gname}:codes"
                s_key = f"{gname}:scales"
                if c_key in prev_delta_data:
                    codes = prev_delta_data[c_key]
                if s_key in prev_delta_data:
                    scales = prev_delta_data[s_key]

            # Get Hadamard rotation params (signs is 1-D, shared across rows)
            block, signs = signs_for(g, gname)
            signs_f = signs.float()

            out_dim, in_dim = codes.shape
            n_groups = in_dim // GROUP
            new_scales = scales.clone()
            improved = 0

            # Process in row chunks to bound memory usage
            for rs in range(0, out_dim, self.ROW_CHUNK):
                re = min(rs + self.ROW_CHUNK, out_dim)

                # Rotate this chunk of teacher rows to Hadamard basis
                w_chunk = fwht(teacher_w[rs:re].float() * signs_f, block)

                # Codes for this chunk (int8 → float32 for math)
                c_chunk = codes[rs:re].float()  # [chunk, in_dim]

                # Reshape to groups
                c_groups = c_chunk.reshape(re - rs, n_groups, GROUP)
                w_groups = w_chunk.reshape(re - rs, n_groups, GROUP)

                # c^T @ c and c^T @ w per group, vectorized
                ctc = (c_groups * c_groups).sum(dim=2)
                ctw = (c_groups * w_groups).sum(dim=2)

                # Optimal scale: s* = ctw / ctc
                nonzero = ctc > 1e-8
                s_star = torch.zeros(re - rs, n_groups)
                s_star[nonzero] = ctw[nonzero] / ctc[nonzero]

                # Old scales for this chunk
                old_s = scales[rs:re].float()

                # Compute errors
                old_err = ((w_groups - old_s.unsqueeze(2) * c_groups) ** 2).sum(dim=2)
                new_err = ((w_groups - s_star.unsqueeze(2) * c_groups) ** 2).sum(dim=2)

                # Update where improved
                better = nonzero & (new_err < old_err - 1e-12)
                new_scales[rs:re][better] = s_star[better].half()
                improved += better.sum().item()

                # Free chunk intermediates
                del w_chunk, c_chunk, c_groups, w_groups, ctc, ctw, s_star, old_s, old_err, new_err

            # Free teacher tensor for this layer
            del teacher_w, signs_f
            gc.collect()

            total_groups += out_dim * n_groups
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
