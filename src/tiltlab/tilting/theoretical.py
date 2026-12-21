"""Exact (quadrature / closed-form) M_theta, theta_n solvers and reference draws."""
from __future__ import annotations

import math

import torch
from scipy.optimize import brentq

from ..distributions.catalog import Distribution


def log_M(dist: Distribution, theta: float) -> float:
    return dist.log_M(theta)


def solve_theta(dist: Distribution, target_log_M: float) -> float:
    """Solve log M_theta = target (log M is increasing in theta > 0 for every catalogued law)."""
    if target_log_M <= 1e-9:
        return 0.0
    hi_cap = dist.theta_M_max
    if math.isfinite(hi_cap):
        hi = hi_cap * (1 - 1e-14)
        if dist.log_M(hi) < target_log_M:
            return hi
    else:
        hi = 1.0
        while dist.log_M(hi) < target_log_M:
            hi *= 2
            if hi > 1e13:
                raise RuntimeError("could not bracket theta")
    return brentq(lambda t: dist.log_M(t) - target_log_M, 1e-12, hi, xtol=1e-13, rtol=1e-13, maxiter=300)


def theta_for_ratio(dist: Distribution, n: int, ratio: float) -> float:
    """theta_n such that M_{theta_n} / n = ratio."""
    return solve_theta(dist, math.log(ratio * n))


def tilted_draws(dist: Distribution, theta: float, n: int, gen: torch.Generator) -> torch.Tensor:
    """Exact i.i.d. draws from P_theta (the reference the SNIS estimator is judged against)."""
    return dist.tilted_sampler(n, theta, gen)
