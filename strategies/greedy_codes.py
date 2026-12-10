"""
Greedy Code Search Strategy — flip codes to minimize reconstruction error.

For each position, evaluates {-1, 0, +1} and keeps the value that minimizes
the reconstruction error. Prioritizes positions with the largest current error.
After flipping, re-runs scale optimization on affected groups.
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


class GreedyCodesStrategy(BaseStrategy):
    name = "greedy_codes"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        strat_cfg = config.get("strategies", {}).get("greedy_codes", {})
        self.max_flips_pct = strat_cfg.get("max_flips_pct", 0.02)
        self.batch_size = strat_cfg.get("batch_size", 65536)

    async def run(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path | None = None,
        prev_delta: Path | None = None,
        work_dir: Path | None = None,
    ) -> StrategyResult:
        work_dir = work_dir or Path("work/greedy_codes")
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        try:
            result = self._search(base_gguf, teacher_dir, prev_delta, work_dir)
            result.gpu_hours = (time.monotonic() - t0) / 3600
            return result
        except Exception as e:
            logger.exception("Greedy code search failed")
            return StrategyResult(success=False, error=str(e))

    def _search(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        prev_delta: Path | None,
        work_dir: Path,
    ) -> StrategyResult:
        sys.path.insert(0, str(Path("ingot")))
        from src.common.gguf.reader import read_header
        from miner.ternary.model import fwht, signs_for, read_pq2, row_perm

        g = read_header(base_gguf)
        teacher_weights = self._load_teacher_weights(teacher_dir)

        delta: dict[str, torch.Tensor] = {}
        total_flips = 0
        total_codes = 0

        for tname, tinfo in g.tensors.items():
            if tinfo.ggml_type != 142:  # PQ2_0
                continue

            codes, scales = read_pq2(base_gguf, g, tname)
            block, signs = signs_for(g, tname)

            # Apply previous delta
            if prev_delta is not None:
                prev = load_file(str(prev_delta))
                if f"{tname}:codes" in prev:
                    codes = prev[f"{tname}:codes"]
                if f"{tname}:scales" in prev:
                    scales = prev[f"{tname}:scales"]

            teacher_w = self._find_teacher_weight(tname, teacher_weights)
            if teacher_w is None:
                delta[f"{tname}:codes"] = codes
                delta[f"{tname}:scales"] = scales
                continue

            # Apply row permutation
            text_config = self._get_text_config(teacher_dir)
            rp = row_perm(tname, text_config)
            if rp is not None:
                teacher_w = teacher_w[rp]

            # Rotate teacher
            w_rotated = fwht(teacher_w.float() * signs.float(), block)

            out_dim, in_dim = codes.shape
            n_groups = in_dim // GROUP
            max_flips = int(out_dim * in_dim * self.max_flips_pct)
            tensor_total = out_dim * in_dim
            total_codes += tensor_total

            logger.info(
                "Greedy search on {t} ({o}x{i}), max_flips={m}",
                t=tname, o=out_dim, i=in_dim, m=max_flips,
            )

            # Compute per-position error
            codes_f = codes.float()
            scales_expanded = scales.float().repeat_interleave(GROUP, dim=1)
            reconstructed = codes_f * scales_expanded
            errors = (w_rotated - reconstructed) ** 2

            # Flatten and sort by error (descending)
            flat_errors = errors.reshape(-1)
            _, sorted_indices = torch.sort(flat_errors, descending=True)

            # Process top positions in batches
            flips = 0
            candidates = sorted_indices[:min(len(sorted_indices), max_flips * 3)]

            for idx in candidates:
                if flips >= max_flips:
                    break

                row = idx.item() // in_dim
                col = idx.item() % in_dim
                grp = col // GROUP
                grp_start = grp * GROUP
                grp_end = grp_start + GROUP

                current_code = codes[row, col].item()
                w_slice = w_rotated[row, grp_start:grp_end]
                c_slice = codes[row, grp_start:grp_end].float()

                best_code = current_code
                best_err = float("inf")

                for candidate in [-1, 0, 1]:
                    # Temporarily set the code
                    c_trial = c_slice.clone()
                    c_trial[col - grp_start] = candidate

                    # Compute optimal scale for this group
                    ctc = (c_trial * c_trial).sum()
                    if ctc < 1e-8:
                        s_opt = torch.tensor(0.0)
                    else:
                        s_opt = (c_trial * w_slice).sum() / ctc

                    err = ((w_slice - s_opt * c_trial) ** 2).sum().item()
                    if err < best_err:
                        best_err = err
                        best_code = candidate
                        best_scale = s_opt

                if best_code != current_code:
                    codes[row, col] = best_code
                    # Recompute scale for the whole group
                    c_grp = codes[row, grp_start:grp_end].float()
                    ctc = (c_grp * c_grp).sum()
                    if ctc >= 1e-8:
                        scales[row, grp] = ((c_grp * w_slice).sum() / ctc).half()
                    flips += 1

            total_flips += flips
            logger.info("{t}: flipped {f} codes", t=tname, f=flips)

            # Final scale re-optimization for all groups
            codes_f = codes.float()
            for row in range(out_dim):
                for grp_idx in range(n_groups):
                    s, e = grp_idx * GROUP, (grp_idx + 1) * GROUP
                    c = codes_f[row, s:e]
                    w = w_rotated[row, s:e]
                    ctc = (c * c).sum()
                    if ctc >= 1e-8:
                        scales[row, grp_idx] = ((c * w).sum() / ctc).half()

            delta[f"{tname}:codes"] = codes.to(torch.int8)
            delta[f"{tname}:scales"] = scales

        out_path = work_dir / "delta_greedy_codes.safetensors"
        save_file(delta, str(out_path))

        logger.info("Greedy search: {f} total flips across all tensors", f=total_flips)

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            codes_flipped=total_flips,
            metadata={"total_codes": total_codes},
        )

    def _load_teacher_weights(self, teacher_dir: Path) -> dict[str, torch.Tensor]:
        from safetensors.torch import load_file as _load
        weights = {}
        for f in sorted(teacher_dir.glob("*.safetensors")):
            weights.update(_load(str(f)))
        return weights

    def _find_teacher_weight(
        self, gguf_name: str, teacher_weights: dict[str, torch.Tensor]
    ) -> torch.Tensor | None:
        for key, val in teacher_weights.items():
            if _normalize_name(gguf_name) in _normalize_name(key):
                return val
        return None

    def _get_text_config(self, teacher_dir: Path) -> Any:
        import json

        cfg_path = teacher_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path) as f:
                return type("Cfg", (), json.load(f))()
        return None


def _normalize_name(name: str) -> str:
    return name.lower().replace("model.", "").replace(".weight", "").replace("_", ".")
