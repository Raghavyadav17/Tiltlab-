"""Adaptive SMC tempering: a resample-move alternative to one-shot SNIS.

Instead of reweighting by e^{theta^T x} in one go (ESS ~ n / M_theta), the tilt is
introduced through a ladder 0 = lam_0 < ... < lam_K = 1.  Each increment d is chosen by
bisection so the incremental weights e^{d theta^T x} keep ESS >= ess_target * n; the
population is then systematically resampled and rejuvenated with unadjusted Langevin moves
targeting p(x) e^{lam theta^T x} (score = score_p(x) + lam * theta).
"""
from __future__ import annotations

import math

import torch

from ..tilting.empirical import ess, normalized_weights, systematic_resample


def _ess_frac(proj: torch.Tensor, d: float) -> float:
    w = normalized_weights(d * proj)
    return float(ess(w)) / proj.numel()


def adaptive_smc_tempering(x0: torch.Tensor, theta: torch.Tensor, score_fn, gen: torch.Generator,
                           ess_target: float = 0.5, n_moves: int = 5, step: float = 0.02,
                           max_stages: int = 2000):
    """Returns ``(particles, info)``; ``score_fn(x) -> grad log p(x)`` (the *untilted* score)."""
    x = x0.clone()
    lam, info = 0.0, {"temps": [0.0], "ess_frac": [], "stages": 0}
    while lam < 1.0 - 1e-12 and info["stages"] < max_stages:
        proj = x @ theta
        remaining = 1.0 - lam
        if _ess_frac(proj, remaining) >= ess_target:
            d = remaining
        else:
            lo, hi = 0.0, remaining
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _ess_frac(proj, mid) >= ess_target else (lo, mid)
            d = max(lo, 1e-9)
        w = normalized_weights(d * proj)
        info["ess_frac"].append(float(ess(w)) / x.shape[0])
        x = x[systematic_resample(w, gen)]
        lam = 1.0 if remaining - d < 1e-12 else lam + d
        for _ in range(n_moves):
            drift = score_fn(x) + lam * theta
            x = x + step * drift + math.sqrt(2 * step) * torch.randn(x.shape, generator=gen, dtype=x.dtype)
        info["temps"].append(lam)
        info["stages"] += 1
    return x, info
