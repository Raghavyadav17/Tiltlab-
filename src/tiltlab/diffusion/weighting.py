"""Exponential-tilt weights and ground truth for the diffusion experiment."""
from __future__ import annotations

import torch

from .sampling import GMM2D


def log_weights(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """theta^T g(x) with g(x) = x ("reward" linear in the sample)."""
    return x @ theta


def tilted_reference(gmm: GMM2D, theta: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    """Exact draws from  p(x) e^{theta^T x} / E[e^{theta^T X}]  (a Gaussian mixture)."""
    return gmm.tilted(theta).sample(n, gen)


def mode_mass(x: torch.Tensor, gmm: GMM2D, w: torch.Tensor | None = None) -> float:
    """(Weighted) fraction of samples on the side of component 1 (the 'target' mode)."""
    axis = gmm.means[1] - gmm.means[0]
    mid = gmm.means.mean(0)
    side = ((x - mid) @ axis > 0).to(torch.float64)
    return float(side.mean() if w is None else (side * w).sum() / w.sum())
