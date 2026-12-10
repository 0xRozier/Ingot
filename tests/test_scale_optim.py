"""Tests for the scale optimization formula with synthetic tensors.

Verifies that for fixed codes c and teacher weights w:
  s* = (c^T @ w) / (c^T @ c)
minimizes ||w - s*c||² and always improves over random scales.
"""

import math

import torch
import pytest


GROUP = 128


def optimal_scale(codes: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute optimal scale s* = (c^T @ w) / (c^T @ c) per group."""
    n_groups = codes.shape[-1] // GROUP
    c = codes.float().reshape(-1, n_groups, GROUP)
    w = w.float().reshape(-1, n_groups, GROUP)
    ctc = (c * c).sum(dim=-1)
    ctw = (c * w).sum(dim=-1)
    s = torch.zeros_like(ctc)
    nonzero = ctc > 1e-8
    s[nonzero] = ctw[nonzero] / ctc[nonzero]
    return s


def reconstruction_error(codes: torch.Tensor, scales: torch.Tensor, w: torch.Tensor) -> float:
    """Total ||w - s*c||²."""
    c = codes.float()
    s_expanded = scales.float().repeat_interleave(GROUP, dim=-1)
    return ((w.float() - s_expanded * c) ** 2).sum().item()


class TestOptimalScaleFormula:
    def test_simple_case(self):
        """All codes +1, uniform weight → scale = mean(w)."""
        codes = torch.ones(1, GROUP, dtype=torch.int8)
        w = torch.full((1, GROUP), 0.5)
        s = optimal_scale(codes, w)
        assert s.shape == (1, 1)
        assert abs(s.item() - 0.5) < 1e-6

    def test_mixed_codes(self):
        """Codes {-1, 0, +1} → verify closed-form solution."""
        torch.manual_seed(42)
        codes = torch.randint(-1, 2, (1, GROUP), dtype=torch.int8)
        w = torch.randn(1, GROUP)
        s = optimal_scale(codes, w)

        # Verify: derivative of ||w - s*c||² w.r.t. s is zero
        c = codes.float().reshape(GROUP)
        ctc = (c * c).sum()
        if ctc > 0:
            s_check = (c * w.reshape(GROUP)).sum() / ctc
            assert abs(s.item() - s_check.item()) < 1e-6

    def test_all_zero_codes(self):
        """All-zero codes → scale should be 0 (don't divide by zero)."""
        codes = torch.zeros(1, GROUP, dtype=torch.int8)
        w = torch.randn(1, GROUP)
        s = optimal_scale(codes, w)
        assert s.item() == 0.0

    def test_optimal_beats_random(self):
        """Optimal scale always has lower error than random scale."""
        torch.manual_seed(123)
        for _ in range(50):
            codes = torch.randint(-1, 2, (4, GROUP * 8), dtype=torch.int8)
            w = torch.randn(4, GROUP * 8)
            s_opt = optimal_scale(codes, w)
            s_rand = torch.randn_like(s_opt) * 0.1

            err_opt = reconstruction_error(codes, s_opt, w)
            err_rand = reconstruction_error(codes, s_rand, w)
            assert err_opt <= err_rand + 1e-6, (
                f"Optimal ({err_opt:.6f}) should be <= random ({err_rand:.6f})"
            )

    def test_optimal_beats_original(self):
        """Optimal scale never degrades vs. original scale."""
        torch.manual_seed(456)
        for _ in range(50):
            codes = torch.randint(-1, 2, (2, GROUP * 4), dtype=torch.int8)
            w = torch.randn(2, GROUP * 4)
            s_orig = torch.randn(2, 4) * 0.05  # random "original" scales
            s_opt = optimal_scale(codes, w)

            err_orig = reconstruction_error(codes, s_orig, w)
            err_opt = reconstruction_error(codes, s_opt, w)
            assert err_opt <= err_orig + 1e-6

    def test_multi_row_multi_group(self):
        """Multiple rows and groups: each group optimized independently."""
        torch.manual_seed(789)
        out_dim, in_dim = 8, GROUP * 16
        codes = torch.randint(-1, 2, (out_dim, in_dim), dtype=torch.int8)
        w = torch.randn(out_dim, in_dim)
        s = optimal_scale(codes, w)
        assert s.shape == (out_dim, 16)

        # Verify each group independently
        for row in range(out_dim):
            for grp in range(16):
                start, end = grp * GROUP, (grp + 1) * GROUP
                c = codes[row, start:end].float()
                w_g = w[row, start:end]
                ctc = (c * c).sum()
                if ctc > 1e-8:
                    expected = (c * w_g).sum() / ctc
                    assert abs(s[row, grp].item() - expected.item()) < 1e-5

    def test_negative_codes_symmetry(self):
        """Negating all codes → scale negated, error unchanged."""
        torch.manual_seed(101)
        codes = torch.randint(-1, 2, (1, GROUP), dtype=torch.int8)
        w = torch.randn(1, GROUP)
        s_pos = optimal_scale(codes, w)
        s_neg = optimal_scale(-codes, w)

        err_pos = reconstruction_error(codes, s_pos, w)
        err_neg = reconstruction_error(-codes, s_neg, w)
        assert abs(err_pos - err_neg) < 1e-5
        # s_neg ≈ -s_pos (when codes are non-zero)
        if codes.abs().sum() > 0:
            assert abs(s_pos.item() + s_neg.item()) < 1e-5

    def test_fp16_quantization_still_improves(self):
        """Scale rounded to FP16 still improves over random FP16 scale."""
        torch.manual_seed(202)
        codes = torch.randint(-1, 2, (4, GROUP * 4), dtype=torch.int8)
        w = torch.randn(4, GROUP * 4)
        s_opt = optimal_scale(codes, w).half()  # quantize to FP16
        s_rand = (torch.randn(4, 4) * 0.1).half()

        err_opt = reconstruction_error(codes, s_opt.float(), w)
        err_rand = reconstruction_error(codes, s_rand.float(), w)
        assert err_opt <= err_rand + 1e-3
