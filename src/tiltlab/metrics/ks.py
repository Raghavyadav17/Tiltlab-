"""Weighted two-sample Kolmogorov-Smirnov distance."""
from __future__ import annotations

import torch


class Ref1D:
    """A (weighted) 1-D reference sample with pre-sorted support for repeated comparisons."""

    def __init__(self, y: torch.Tensor, v: torch.Tensor | None = None):
        y = y.to(torch.float64).flatten()
        order = torch.argsort(y)
        self.y = y[order]
        if v is None:
            m = y.numel()
            self.cum = torch.arange(1, m + 1, dtype=torch.float64) / m
        else:
            self.cum = torch.cumsum(v.to(torch.float64).flatten()[order], 0)
            self.cum = self.cum / self.cum[-1]

    def cdf(self, z: torch.Tensor) -> torch.Tensor:
        idx = torch.searchsorted(self.y, z, right=True)
        padded = torch.cat([torch.zeros(1, dtype=torch.float64), self.cum])
        return padded[idx]


def weighted_ks(x: torch.Tensor, w: torch.Tensor, ref: Ref1D) -> float:
    """sup_z | sum_i w_i 1[x_i <= z] - F_ref(z) |, evaluated exactly at all jump points."""
    x = x.to(torch.float64).flatten()
    order = torch.argsort(x)
    xs = x[order]
    cw = torch.cumsum(w.to(torch.float64).flatten()[order], 0)
    cw = cw / cw[-1]
    padded = torch.cat([torch.zeros(1, dtype=torch.float64), cw])
    # at the sample's own jump points (right limit / left limit)
    Fr_at_x = ref.cdf(xs)
    Fr_at_x_left = ref.cdf(torch.nextafter(xs, xs - 1))
    d1 = torch.maximum((cw - Fr_at_x).abs(), (padded[:-1] - Fr_at_x_left).abs()).max()
    # at the reference's jump points
    Fx_at_y = padded[torch.searchsorted(xs, ref.y, right=True)]
    padded_r = torch.cat([torch.zeros(1, dtype=torch.float64), ref.cum])
    d2 = (Fx_at_y - ref.cum).abs().max()
    d3 = (Fx_at_y - padded_r[:-1]).abs().max()
    return float(torch.max(torch.stack([d1, d2, d3])))
