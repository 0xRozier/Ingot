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
from strategies.scale_optim import (
    _ingot_path,
    _load_text_config,
    _build_gguf_to_hf,
    _load_teacher_weights,
    GROUP,
)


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
        sys.path.insert(0, _ingot_path())
        from miner.ternary.model import fwht, signs_for, read_pq2, row_perm
        from src.common.gguf.reader import read_header

        g = read_header(base_gguf)
        text_config = _load_text_config(teacher_dir)
        gguf_to_hf = _build_gguf_to_hf(text_config)
        teacher_weights = _load_teacher_weights(teacher_dir)

        # Load previous delta once
        prev_data: dict[str, torch.Tensor] | None = None
        if prev_delta is not None:
            prev_data = load_file(str(prev_delta))

        delta: dict[str, torch.Tensor] = {}
        total_flips = 0
        total_codes = 0

        for gname, hf_path in gguf_to_hf.items():
            if gname not in g.tensors:
                continue
            tinfo = g.tensors[gname]
            if tinfo.ggml_type != 142:  # PQ2_0
                continue

            # Resolve teacher weight
            teacher_key = hf_path + ".weight"
            if teacher_key not in teacher_weights:
                teacher_key = hf_path
            if teacher_key not in teacher_weights:
                logger.warning("No teacher weight for {g}", g=gname)
                continue

            teacher_w = teacher_weights[teacher_key]

            # Read codes/scales from GGUF, apply row perm to HF order
            codes, scales = read_pq2(base_gguf, g, gname)
            rp = row_perm(gname, text_config)
            if rp is not None:
                codes, scales = codes[rp], scales[rp]

            # Override with previous delta
            if prev_data is not None:
                if f"{gname}:codes" in prev_data:
                    codes = prev_data[f"{gname}:codes"]
                if f"{gname}:scales" in prev_data:
                    scales = prev_data[f"{gname}:scales"]

            # Hadamard rotation
            block, signs = signs_for(g, gname)
            w_rotated = fwht(teacher_w.float() * signs.float(), block)

            out_dim, in_dim = codes.shape
            n_groups = in_dim // GROUP
            max_flips = int(out_dim * in_dim * self.max_flips_pct)
            total_codes += out_dim * in_dim

            logger.info(
                "Greedy search on {g} ({o}x{i}), max_flips={m}",
                g=gname, o=out_dim, i=in_dim, m=max_flips,
            )

            # Compute per-position reconstruction error
            codes_f = codes.float()
            scales_expanded = scales.float().repeat_interleave(GROUP, dim=1)
            reconstructed = codes_f * scales_expanded
            errors = (w_rotated - reconstructed) ** 2

            # Flatten, sort by error descending
            flat_errors = errors.reshape(-1)
            _, sorted_indices = torch.sort(flat_errors, descending=True)

            # Process top candidates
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
                best_scale = scales[row, grp].float()

                for candidate in [-1, 0, 1]:
                    c_trial = c_slice.clone()
                    c_trial[col - grp_start] = candidate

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
            logger.info("{g}: flipped {f} codes", g=gname, f=flips)

            # Final global scale re-optimization for all groups
            codes_f = codes.float()
            for row in range(out_dim):
                c_row = codes_f[row].reshape(n_groups, GROUP)
                w_row = w_rotated[row].reshape(n_groups, GROUP)
                ctc = (c_row * c_row).sum(dim=1)
                ctw = (c_row * w_row).sum(dim=1)
                nonzero = ctc > 1e-8
                new_s = torch.zeros(n_groups)
                new_s[nonzero] = ctw[nonzero] / ctc[nonzero]
                scales[row, nonzero] = new_s[nonzero].half()

            delta[f"{gname}:codes"] = codes.to(torch.int8)
            delta[f"{gname}:scales"] = scales

        out_path = work_dir / "delta_greedy_codes.safetensors"
        save_file(delta, str(out_path))

        logger.info("Greedy search: {f} total flips across all tensors", f=total_flips)

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            codes_flipped=total_flips,
            metadata={"total_codes": total_codes},
        )
