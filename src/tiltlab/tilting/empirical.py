"""Self-normalised importance sampling (SNIS) for exponentially tilted targets.

Everything is computed from *log-weights* ``logw_i = theta^T g(X_i)`` with
log-sum-exp stabilisation, so arbitrarily large ``theta`` never over/underflows.
All functions act on the last dimension, so a leading batch dim (replications)
is allowed.
"""
from __future__ import annotations

import torch


def log_normalizer(logw: torch.Tensor) -> torch.Tensor:
    """log sum_i exp(logw_i)."""
    return torch.logsumexp(logw, dim=-1)


def normalized_weights(logw: torch.Tensor) -> torch.Tensor:
    """w_i = exp(logw_i) / sum_j exp(logw_j), computed as a stable softmax."""
    return torch.softmax(logw, dim=-1)


def snis_probability(logw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """P(R_{n,theta} in A) = sum_i e^{logw_i} 1[X_i in A] / sum_i e^{logw_i}  (log-sum-exp form)."""
    neg_inf = torch.tensor(float("-inf"), dtype=logw.dtype)
    num = torch.logsumexp(torch.where(mask, logw, neg_inf), dim=-1)
    return torch.exp(num - log_normalizer(logw))


def ess(w: torch.Tensor) -> torch.Tensor:
    """Effective sample size 1 / sum_i w_i^2 (w already normalised)."""
    return 1.0 / (w * w).sum(dim=-1)


def top1_share(w: torch.Tensor) -> torch.Tensor:
    """max_i w_i : share of the total weight carried by the heaviest sample."""
    return w.max(dim=-1).values


def m_hat(w: torch.Tensor) -> torch.Tensor:
    """n * sum_i w_i^2 = n / ESS, the plug-in estimate of M_theta."""
    return w.shape[-1] * (w * w).sum(dim=-1)


def weight_summary(logw: torch.Tensor) -> dict[str, torch.Tensor]:
    w = normalized_weights(logw)
    n = w.shape[-1]
    e = ess(w)
    return {"w": w, "ess": e, "ess_frac": e / n, "top1": top1_share(w), "n_over_ess": n / e}


def systematic_resample(w: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Systematic resampling of a single weight vector ``w`` (sums to 1).

    Returns ``n`` indices.  One uniform draw, strata positions (k+U)/n; each index i
    is selected floor(n w_i) or ceil(n w_i) times (minimum-variance resampler).
    """
    n = w.shape[-1]
    cdf = torch.cumsum(w.to(torch.float64), dim=-1)
    cdf = cdf / cdf[-1]
    cdf[-1] = 1.0 + 1e-12                                   # guard against round-off
    u = torch.rand(1, generator=gen, dtype=torch.float64)
    pos = (torch.arange(n, dtype=torch.float64) + u) / n
    return torch.searchsorted(cdf, pos).clamp_(max=n - 1)


def snis_resample(x: torch.Tensor, logw: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Draw an equally weighted sample approximating the tilted law."""
    return x[systematic_resample(normalized_weights(logw), gen)]
