"""1-D and sliced Wasserstein-1 distances between weighted empirical measures."""
from __future__ import annotations

import torch

from .ks import Ref1D


def w1_weighted(x: torch.Tensor, w: torch.Tensor, ref: Ref1D) -> float:
    """W1 = int |F_x(z) - F_ref(z)| dz for weighted sample (x, w) vs a Ref1D."""
    x = x.to(torch.float64).flatten()
    order = torch.argsort(x)
    xs = x[order]
    cw = torch.cumsum(w.to(torch.float64).flatten()[order], 0)
    cw = cw / cw[-1]
    z = torch.sort(torch.cat([xs, ref.y])).values
    pad_x = torch.cat([torch.zeros(1, dtype=torch.float64), cw])
    Fx = pad_x[torch.searchsorted(xs, z, right=True)]
    Fr = ref.cdf(z)
    return float(((Fx - Fr).abs()[:-1] * (z[1:] - z[:-1])).sum())


def sliced_w1(X: torch.Tensor, w: torch.Tensor, Y: torch.Tensor, n_dir: int = 64,
              gen: torch.Generator | None = None) -> float:
    """Average W1 over random 1-D projections (X weighted by w, Y uniformly weighted)."""
    d = X.shape[-1]
    dirs = torch.randn(n_dir, d, generator=gen, dtype=torch.float64)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    tot = 0.0
    for u in dirs:
        tot += w1_weighted(X @ u, w, Ref1D(Y @ u))
    return tot / n_dir
