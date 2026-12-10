"""
Greedy Code Search Strategy — flip codes to minimize reconstruction error.

For each position, evaluates {-1, 0, +1} and keeps the value that minimizes
the reconstruction error. Prioritizes positions with the largest current error.
After flipping, re-runs scale optimization on affected groups.

Supports checkpoint/resume: saves progress after each tensor to a checkpoint
file in work_dir. On restart, skips already-processed tensors.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from safetensors.torch import save_file, load_file

from strategies.base import BaseStrategy, StrategyResult
from strategies.scale_optim import (
    _ensure_ingot_paths,
    _load_text_config,
    _build_gguf_to_hf,
    _load_teacher_weights,
    _resolve_teacher_key,
    GROUP,
)

# Row-chunk size for memory-bounded operations
ROW_CHUNK = 8192


class GreedyCodesStrategy(BaseStrategy):
    name = "greedy_codes"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        strat_cfg = config.get("strategies", {}).get("greedy_codes", {})
        self.max_flips_pct = strat_cfg.get("max_flips_pct", 0.02)
        self.max_flips_cap = strat_cfg.get("max_flips_cap", 500_000)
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
        _ensure_ingot_paths()
        from miner.ternary.model import fwht, signs_for, read_pq2, row_perm
        from common.gguf.reader import read_header

        g = read_header(base_gguf)
        text_config = _load_text_config(teacher_dir)
        gguf_to_hf = _build_gguf_to_hf(text_config)
        teacher_weights = _load_teacher_weights(teacher_dir)

        # Load previous delta once
        prev_data: dict[str, torch.Tensor] | None = None
        if prev_delta is not None:
            prev_data = load_file(str(prev_delta))

        # Checkpoint support: load existing progress
        ckpt_path = work_dir / "checkpoint.safetensors"
        delta: dict[str, torch.Tensor] = {}
        done_tensors: set[str] = set()
        total_flips = 0
        total_codes = 0

        if ckpt_path.exists():
            delta = dict(load_file(str(ckpt_path)))
            done_tensors = {k.split(":")[0] for k in delta}
            # Restore flip count from metadata file
            meta_path = work_dir / "checkpoint_meta.txt"
            if meta_path.exists():
                for line in meta_path.read_text().splitlines():
                    k, v = line.split("=", 1)
                    if k == "total_flips":
                        total_flips = int(v)
                    elif k == "total_codes":
                        total_codes = int(v)
            logger.info(
                "Resuming from checkpoint: {n} tensors done, {f} flips so far",
                n=len(done_tensors), f=total_flips,
            )

        for gname, hf_path in gguf_to_hf.items():
            if gname not in g.tensors:
                continue
            tinfo = g.tensors[gname]
            if tinfo.ggml_type != 142:  # PQ2_0
                continue

            # Skip already checkpointed tensors
            if gname in done_tensors:
                continue

            # Resolve teacher weight (lazy-loaded)
            teacher_key = _resolve_teacher_key(hf_path, teacher_weights)
            if teacher_key is None:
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

            # Hadamard rotation params
            block, signs = signs_for(g, gname)
            signs_f = signs.float()

            out_dim, in_dim = codes.shape
            n_groups = in_dim // GROUP
            max_flips = min(int(out_dim * in_dim * self.max_flips_pct), self.max_flips_cap)
            total_codes += out_dim * in_dim

            logger.info(
                "Greedy search on {g} ({o}x{i}), max_flips={m}",
                g=gname, o=out_dim, i=in_dim, m=max_flips,
            )

            # Phase 1: Compute w_rotated in chunks
            # Use float16 for large tensors to stay within RAM (auto-promotes in math ops)
            tensor_bytes = out_dim * in_dim * 4
            store_dtype = torch.float16 if tensor_bytes > 1_000_000_000 else torch.float32
            w_rotated = torch.empty(out_dim, in_dim, dtype=store_dtype)
            for rs in range(0, out_dim, ROW_CHUNK):
                re = min(rs + ROW_CHUNK, out_dim)
                w_rotated[rs:re] = fwht(teacher_w[rs:re].float() * signs_f, block).to(store_dtype)
            del teacher_w
            gc.collect()
            if store_dtype == torch.float16:
                logger.info("Using float16 storage for {g} ({mb:.0f}MB)", g=gname, mb=tensor_bytes/2/1e6)

            # Phase 2: Find top-K error positions in chunks (memory-bounded)
            n_candidates = min(out_dim * in_dim, max_flips * 3)
            top_errors_list = []
            top_indices_list = []
            for rs in range(0, out_dim, ROW_CHUNK):
                re = min(rs + ROW_CHUNK, out_dim)
                c_chunk = codes[rs:re].float()
                s_expanded = scales[rs:re].float().repeat_interleave(GROUP, dim=1)
                err_chunk = (w_rotated[rs:re] - c_chunk * s_expanded) ** 2
                flat = err_chunk.reshape(-1)
                k = min(n_candidates, flat.numel())
                vals, inds = torch.topk(flat, k)
                # Convert chunk-local indices to global flat indices
                top_errors_list.append(vals)
                top_indices_list.append(inds + rs * in_dim)
                del c_chunk, s_expanded, err_chunk, flat

            # Merge top-K across chunks
            all_errors = torch.cat(top_errors_list)
            all_indices = torch.cat(top_indices_list)
            _, sort_idx = torch.sort(all_errors, descending=True)
            candidates = all_indices[sort_idx[:n_candidates]]
            del all_errors, all_indices, top_errors_list, top_indices_list

            # Phase 3: Flip loop — random access to w_rotated (kept in memory)
            flips = 0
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

            # Phase 4: Final global scale re-optimization in chunks
            for rs in range(0, out_dim, ROW_CHUNK):
                re = min(rs + ROW_CHUNK, out_dim)
                c_groups = codes[rs:re].float().reshape(re - rs, n_groups, GROUP)
                w_groups = w_rotated[rs:re].reshape(re - rs, n_groups, GROUP)
                ctc = (c_groups * c_groups).sum(dim=2)
                ctw = (c_groups * w_groups).sum(dim=2)
                nonzero = ctc > 1e-8
                new_s = torch.zeros(re - rs, n_groups)
                new_s[nonzero] = ctw[nonzero] / ctc[nonzero]
                scales[rs:re][nonzero] = new_s[nonzero].half()
                del c_groups, w_groups

            del w_rotated, signs_f
            gc.collect()

            delta[f"{gname}:codes"] = codes.to(torch.int8)
            delta[f"{gname}:scales"] = scales

            # Checkpoint: save after each tensor
            save_file(delta, str(ckpt_path))
            meta_path = work_dir / "checkpoint_meta.txt"
            meta_path.write_text(f"total_flips={total_flips}\ntotal_codes={total_codes}\n")
            logger.info("Checkpoint saved ({n} tensors)", n=len(delta) // 2)

        # Final output
        out_path = work_dir / "delta_greedy_codes.safetensors"
        save_file(delta, str(out_path))

        # Clean up checkpoint
        if ckpt_path.exists():
            ckpt_path.unlink()
        meta_path = work_dir / "checkpoint_meta.txt"
        if meta_path.exists():
            meta_path.unlink()

        logger.info("Greedy search: {f} total flips across all tensors", f=total_flips)

        return StrategyResult(
            success=True,
            output_path=str(out_path),
            codes_flipped=total_flips,
            metadata={"total_codes": total_codes},
        )
