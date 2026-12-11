"""
Greedy Code Search Strategy — flip codes to minimize reconstruction error.

For each group, evaluates every position × {-1, 0, +1} to find the single
flip that maximally reduces ||w_rotated - s*c||². Uses closed-form error:
    err = ||w||² − (c·w)²/(c·c)
so computing the error delta from changing one code is O(1) per group
given precomputed base dot products.

Multi-pass: each pass finds the best flip per group (all groups in parallel),
applies them all, then repeats until convergence or max_flips reached.

Supports checkpoint/resume via work_dir/checkpoint.safetensors.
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
        self.max_passes = strat_cfg.get("max_passes", 20)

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

        # Checkpoint support: per-tensor files in work_dir/ckpt/
        # Each tensor saves to its own small file (~30-50MB) instead of
        # rewriting one giant file (which was O(n²) total I/O).
        ckpt_dir = work_dir / "ckpt"
        ckpt_dir.mkdir(exist_ok=True)
        delta: dict[str, torch.Tensor] = {}
        done_tensors: set[str] = set()
        total_flips = 0
        total_codes = 0

        # Also support legacy single-file checkpoint for migration
        old_ckpt = work_dir / "checkpoint.safetensors"
        if old_ckpt.exists():
            legacy = load_file(str(old_ckpt))
            # Split into per-tensor files
            tensors_in_legacy = {k.split(":")[0] for k in legacy}
            for tname in tensors_in_legacy:
                per_file = ckpt_dir / f"{tname.replace('.', '_')}.safetensors"
                if not per_file.exists():
                    t_data = {f"{tname}:codes": legacy[f"{tname}:codes"],
                              f"{tname}:scales": legacy[f"{tname}:scales"]}
                    save_file(t_data, str(per_file))
            del legacy
            gc.collect()
            old_ckpt.unlink()
            logger.info("Migrated legacy checkpoint ({n} tensors)", n=len(tensors_in_legacy))

        # Discover already-checkpointed tensors
        meta_path = work_dir / "checkpoint_meta.txt"
        for sf in ckpt_dir.glob("*.safetensors"):
            ckpt_data = load_file(str(sf))
            for k in ckpt_data:
                done_tensors.add(k.split(":")[0])
            delta.update(ckpt_data)
            del ckpt_data

        if meta_path.exists():
            for line in meta_path.read_text().splitlines():
                k, v = line.split("=", 1)
                if k == "total_flips":
                    total_flips = int(v)
                elif k == "total_codes":
                    total_codes = int(v)

        if done_tensors:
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

            if gname in done_tensors:
                continue

            teacher_key = _resolve_teacher_key(hf_path, teacher_weights)
            if teacher_key is None:
                logger.warning("No teacher weight for {g}", g=gname)
                continue

            teacher_w = teacher_weights[teacher_key]

            codes, scales = read_pq2(base_gguf, g, gname)
            rp = row_perm(gname, text_config)
            if rp is not None:
                codes, scales = codes[rp], scales[rp]

            if prev_data is not None:
                if f"{gname}:codes" in prev_data:
                    codes = prev_data[f"{gname}:codes"]
                if f"{gname}:scales" in prev_data:
                    scales = prev_data[f"{gname}:scales"]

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
            tensor_bytes = out_dim * in_dim * 4
            store_dtype = torch.float16 if tensor_bytes > 1_000_000_000 else torch.float32
            w_rotated = torch.empty(out_dim, in_dim, dtype=store_dtype)
            for rs in range(0, out_dim, ROW_CHUNK):
                re = min(rs + ROW_CHUNK, out_dim)
                w_rotated[rs:re] = fwht(teacher_w[rs:re].float() * signs_f, block).to(store_dtype)
            del teacher_w
            gc.collect()
            if store_dtype == torch.float16:
                logger.info("  float16 storage ({mb:.0f}MB)", mb=tensor_bytes / 2 / 1e6)

            # Phase 2+3: Multi-pass vectorized greedy flips
            # Each pass finds the best single flip per group (all groups in parallel).
            # Uses closed-form: err = ||w||² − (c·w)²/(c·c), so changing one code
            # only requires updating two precomputed dot products per group.
            flips = self._vectorized_flips(
                codes, w_rotated, out_dim, in_dim, n_groups, max_flips,
            )

            total_flips += flips
            logger.info("{g}: flipped {f} codes", g=gname, f=flips)

            # Phase 4: Final global scale re-optimization in chunks
            for rs in range(0, out_dim, ROW_CHUNK):
                re = min(rs + ROW_CHUNK, out_dim)
                c_groups = codes[rs:re].float().reshape(re - rs, n_groups, GROUP)
                w_groups = w_rotated[rs:re].float().reshape(re - rs, n_groups, GROUP)
                ctc = (c_groups * c_groups).sum(dim=2)
                ctw = (c_groups * w_groups).sum(dim=2)
                nonzero = ctc > 1e-8
                new_s = torch.zeros(re - rs, n_groups)
                new_s[nonzero] = ctw[nonzero] / ctc[nonzero]
                scales[rs:re][nonzero] = new_s[nonzero].half()
                del c_groups, w_groups

            del w_rotated, signs_f
            gc.collect()

            codes_i8 = codes.to(torch.int8)
            delta[f"{gname}:codes"] = codes_i8
            delta[f"{gname}:scales"] = scales

            # Checkpoint: write only this tensor's data (~30-50MB, fast)
            per_file = ckpt_dir / f"{gname.replace('.', '_')}.safetensors"
            save_file({f"{gname}:codes": codes_i8, f"{gname}:scales": scales}, str(per_file))
            meta_path = work_dir / "checkpoint_meta.txt"
            meta_path.write_text(f"total_flips={total_flips}\ntotal_codes={total_codes}\n")
            logger.info("  Checkpoint saved ({n} tensors)", n=len(delta) // 2)

        # Final output — merge all per-tensor deltas
        out_path = work_dir / "delta_greedy_codes.safetensors"
        save_file(delta, str(out_path))

        # Clean up checkpoint files
        import shutil
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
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

    def _vectorized_flips(
        self,
        codes: torch.Tensor,
        w_rotated: torch.Tensor,
        out_dim: int,
        in_dim: int,
        n_groups: int,
        max_flips: int,
    ) -> int:
        """Multi-pass vectorized greedy code flipping.

        Each pass evaluates all 128 positions × 3 candidates per group
        simultaneously using precomputed dot products. Finds the single
        best flip per group, applies all of them, then repeats.

        For a 4096×4096 tensor (~131K groups), each pass takes ~1-2 seconds.
        """
        flips = 0

        for pass_num in range(1, self.max_passes + 1):
            if flips >= max_flips:
                break

            pass_flips = 0

            for rs in range(0, out_dim, ROW_CHUNK):
                if flips + pass_flips >= max_flips:
                    break
                re = min(rs + ROW_CHUNK, out_dim)
                chunk_rows = re - rs
                chunk_N = chunk_rows * n_groups

                # Reshape to [num_groups_in_chunk, GROUP]
                c = codes[rs:re].float().reshape(chunk_N, GROUP)
                w = w_rotated[rs:re].float().reshape(chunk_N, GROUP)

                # Precompute base dot products per group
                ww = (w * w).sum(1)        # [cN] — ||w||² per group
                ctc_base = (c * c).sum(1)  # [cN] — c·c per group
                ctw_base = (c * w).sum(1)  # [cN] — c·w per group

                # Current error: ||w||² − (c·w)²/(c·c)
                current_err = ww - torch.where(
                    ctc_base > 1e-8,
                    ctw_base ** 2 / ctc_base.clamp(min=1e-8),
                    torch.zeros_like(ww),
                )

                # Find the best single flip per group.
                # For position j with candidate v:
                #   ctc_trial = ctc_base − c[j]² + v²
                #   ctw_trial = ctw_base − c[j]·w[j] + v·w[j]
                #   trial_err = ww − ctw_trial²/ctc_trial
                #   reduction  = current_err − trial_err
                best_red = torch.zeros(chunk_N)
                best_pos = torch.zeros(chunk_N, dtype=torch.long)
                best_val = torch.zeros(chunk_N, dtype=torch.int8)

                for j in range(GROUP):
                    c_j = c[:, j]      # [cN]
                    w_j = w[:, j]      # [cN]
                    cj_sq = c_j * c_j  # c[j]²
                    cj_wj = c_j * w_j  # c[j]·w[j]

                    for v in (-1, 0, 1):
                        ctc_t = ctc_base - cj_sq + (v * v)
                        ctw_t = ctw_base - cj_wj + v * w_j
                        trial_err = ww - torch.where(
                            ctc_t > 1e-8,
                            ctw_t ** 2 / ctc_t.clamp(min=1e-8),
                            torch.zeros_like(ww),
                        )
                        red = current_err - trial_err

                        improved = red > best_red + 1e-12
                        best_red[improved] = red[improved]
                        best_pos[improved] = j
                        best_val[improved] = v

                # Apply improvements (capped at remaining budget)
                improved_mask = best_red > 1e-12
                improved_idx = improved_mask.nonzero(as_tuple=True)[0]

                if len(improved_idx) > 0:
                    remaining = max_flips - flips - pass_flips
                    if len(improved_idx) > remaining:
                        _, top_k = best_red[improved_idx].topk(remaining)
                        improved_idx = improved_idx[top_k]

                    # Map group indices back to (row, col) in the codes tensor
                    g_row = improved_idx // n_groups
                    g_grp = improved_idx % n_groups
                    final_rows = (rs + g_row).long()
                    final_cols = (g_grp * GROUP + best_pos[improved_idx]).long()

                    codes[final_rows, final_cols] = best_val[improved_idx]
                    pass_flips += len(improved_idx)

                del c, w, ww, ctc_base, ctw_base, current_err

            flips += pass_flips
            logger.info("  Pass {p}: {f} flips (total: {t})", p=pass_num, f=pass_flips, t=flips)

            if pass_flips == 0:
                break

        return flips
