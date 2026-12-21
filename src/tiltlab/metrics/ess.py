"""ESS-related diagnostics tied to the central quantity M_theta."""
from __future__ import annotations

import torch


def ess_times_M_over_n(ess: torch.Tensor, M: float, n: int) -> torch.Tensor:
    """rho = ESS * M_theta / n.  rho ~ 1 when M/n -> 0 (ESS ~ n/M); rho ~ M/n when weights collapse (ESS -> 1)."""
    return ess * M / n


def regime_label(ratio: float, lo: float = 0.1, hi: float = 10.0) -> str:
    """Heuristic finite-n label for M_theta / n (the limits are asymptotic, thresholds are conventions)."""
    return "accurate" if ratio < lo else ("critical" if ratio <= hi else "collapse")
