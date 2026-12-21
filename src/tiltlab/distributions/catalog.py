"""Catalog of base distributions used in the study.

Every entry exposes, for a scalar tilt parameter ``theta``:

* ``sampler(n, gen)``            i.i.d. draws from the base law ``P``
* ``log_tilt(x, theta)``         ``theta^T g(x)`` (the log-weight)
* ``log_mgf(theta)``             ``log E[exp(theta^T g(X))]`` (exact / quadrature)
* ``tilted_sampler(n, theta, gen)``  exact draws from the tilted law ``P_theta``
* ``project(x)``                 1-D statistic used for KS / Wasserstein diagnostics

For multivariate ``gaussian_d`` the tilt is ``theta * u^T x`` along a fixed unit
direction ``u``, so ``theta`` is always a scalar.  For ``pareto_2`` the tilt
statistic is ``g(x) = log x`` because ``E[exp(theta x)] = inf`` for every
``theta > 0`` (heavy tails); this is the *out-of-scope control*.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from scipy import stats
from scipy.special import gammaln

DT = torch.float64
_GRID_N = 200_001


def _u(n: int, gen: torch.Generator) -> torch.Tensor:
    return torch.rand(n, generator=gen, dtype=DT).clamp_(1e-300, 1 - 1e-16)


# --------------------------------------------------------------------------- #
# Quadrature helpers for bounded distributions near their supremum.
# With x = sup - u/theta the tilted density is  prop. to  f(sup - u/theta) e^{-u}.
# --------------------------------------------------------------------------- #
def _grid(logpdf: Callable, sup: float, width: float, theta: float):
    U = min(60.0, theta * width)
    u = np.linspace(0.0, U, _GRID_N)
    x = sup - u / theta
    with np.errstate(divide="ignore"):
        lw = logpdf(x) - u
    return x, u, lw


def _grid_log_mgf(logpdf, sup, width, theta: float) -> float:
    if theta <= 1e-12:
        return 0.0
    x, u, lw = _grid(logpdf, sup, width, theta)
    h = u[1] - u[0]
    tw = np.full(u.shape, h)
    tw[0] = tw[-1] = h / 2
    m = np.max(lw)
    log_int = m + math.log(np.sum(tw * np.exp(lw - m)))  # int f(x)e^{theta(x-sup)}dx * theta
    return theta * sup + log_int - math.log(theta)


def _grid_tilted_draws(logpdf, sup, width, theta, n, gen):
    x, u, lw = _grid(logpdf, sup, width, theta)
    p = np.exp(lw - np.max(lw))
    cdf = np.concatenate([[0.0], np.cumsum((p[1:] + p[:-1]) / 2)])
    cdf /= cdf[-1]
    v = torch.rand(n, generator=gen, dtype=DT).numpy()
    return torch.from_numpy(np.interp(v, cdf, x))


@dataclass
class Distribution:
    name: str
    label: str
    family: str                      # bounded | unbounded | heavy_out_of_scope
    dim: int
    sampler: Callable
    log_tilt: Callable
    log_mgf: Callable
    tilted_sampler: Callable
    project: Callable = lambda x: x
    theta_M_max: float = math.inf    # M_theta finite iff theta < theta_M_max
    theta_max: float = math.inf      # tilt exists iff theta < theta_max
    alpha: float | None = None       # Weibull-regime exponent (bounded only)
    tail_c: float | None = None      # f(sup - t) ~ tail_c * t^(alpha-1)
    sup: float | None = None
    note: str = ""

    @property
    def out_of_scope(self) -> bool:
        return self.family == "heavy_out_of_scope"

    def log_M(self, theta: float) -> float:
        """Exact log M_theta = log E e^{2 theta g} - 2 log E e^{theta g}."""
        if theta >= self.theta_M_max:
            return math.inf
        return self.log_mgf(2 * theta) - 2 * self.log_mgf(theta)

    def M(self, theta: float) -> float:
        lm = self.log_M(theta)
        return math.exp(lm) if lm < 700 else math.inf

    def asymptotic_M(self, theta: float) -> float:
        """Large-theta asymptote  theta^alpha / (c Gamma(alpha) 2^alpha)  (bounded only)."""
        if self.alpha is None:
            raise ValueError(f"{self.name} has no Weibull-regime asymptote")
        return theta ** self.alpha / (self.tail_c * math.gamma(self.alpha) * 2 ** self.alpha)


# --------------------------------------------------------------------------- #
# Bounded, Weibull-regime
# --------------------------------------------------------------------------- #
def _beta_2_5() -> Distribution:
    law = stats.beta(2, 5)
    lp = law.logpdf
    def sampler(n, gen):
        return torch.from_numpy(law.ppf(_u(n, gen).numpy()))
    def tilted(n, theta, gen):
        return sampler(n, gen) if theta <= 1e-12 else _grid_tilted_draws(lp, 1.0, 1.0, theta, n, gen)
    # f(1-t) ~ 30 t^4  =>  alpha = 5, c = 30
    return Distribution("beta_2_5", "Beta(2,5)", "bounded", 1, sampler, lambda x, th: th * (x - 1.0),
                        lambda th: _grid_log_mgf(lp, 1.0, 1.0, th), tilted,
                        alpha=5.0, tail_c=30.0, sup=1.0,
                        note="bounded, alpha=5 (density ~ (1-x)^4 at the supremum)")


def _uniform() -> Distribution:
    def sampler(n, gen):
        return _u(n, gen)
    def log_mgf(th):
        return 0.0 if th <= 1e-12 else th + math.log(-math.expm1(-th)) - math.log(th)
    def tilted(n, theta, gen):
        if theta <= 1e-12:
            return sampler(n, gen)
        v = _u(n, gen)
        # inverse CDF of density prop. to e^{theta x} on [0,1], overflow-free form
        return 1.0 + torch.log(v + (1 - v) * math.exp(-theta)) / theta
    return Distribution("uniform_0_1", "Uniform(0,1)", "bounded", 1, sampler, lambda x, th: th * (x - 1.0),
                        log_mgf, tilted, alpha=1.0, tail_c=1.0, sup=1.0,
                        note="bounded, alpha=1 (flat density at the supremum)")


def _weibull_k3() -> Distribution:
    law = stats.weibull_max(3)
    lp = law.logpdf
    def sampler(n, gen):
        return -(-torch.log(_u(n, gen))).pow(1 / 3)
    def tilted(n, theta, gen):
        return sampler(n, gen) if theta <= 1e-12 else _grid_tilted_draws(lp, 0.0, 6.0, theta, n, gen)
    return Distribution("weibull_k3", "Weibull(k=3), reversed", "bounded", 1, sampler,
                        lambda x, th: th * x, lambda th: _grid_log_mgf(lp, 0.0, 6.0, th), tilted,
                        alpha=3.0, tail_c=3.0, sup=0.0,
                        note="reversed Weibull, bounded above by 0, alpha=3")


# --------------------------------------------------------------------------- #
# Unbounded light-tailed
# --------------------------------------------------------------------------- #
def _exp_5(lam: float = 5.0) -> Distribution:
    def sampler(n, gen):
        return -torch.log1p(-_u(n, gen)) / lam
    def tilted(n, theta, gen):
        return -torch.log1p(-_u(n, gen)) / (lam - theta)      
    def log_mgf(th):
        return math.inf if th >= lam else math.log(lam) - math.log(lam - th)
    return Distribution("exp_5", f"Exp(rate={lam:g})", "unbounded", 1, sampler,
                        lambda x, th: th * x, log_mgf, tilted,
                        theta_M_max=lam / 2, theta_max=lam,
                        note="light-tailed; M_theta finite iff theta < lambda/2 and diverges there")


def _gaussian_1d() -> Distribution:
    def sampler(n, gen):
        return torch.randn(n, generator=gen, dtype=DT)
    def tilted(n, theta, gen):
        return sampler(n, gen) + theta                       # N(theta, 1)
    return Distribution("gaussian_1d", "N(0,1)", "unbounded", 1, sampler, lambda x, th: th * x,
                        lambda th: th * th / 2, tilted, note="alpha=2 light tail; M_theta = exp(theta^2)")


def _gaussian_d(d: int = 10) -> Distribution:
    u = torch.ones(d, dtype=DT) / math.sqrt(d)
    def sampler(n, gen):
        return torch.randn(n, d, generator=gen, dtype=DT)
    def tilted(n, theta, gen):
        return sampler(n, gen) + theta * u                   # N(theta u, I)
    return Distribution("gaussian_d", f"N(0,I_{d})", "unbounded", d, sampler,
                        lambda x, th: th * (x @ u), lambda th: th * th / 2, tilted,
                        project=lambda x: x @ u,
                        note=f"{d}-dim Gaussian tilted along a unit direction; M_theta = exp(theta^2)")


# --------------------------------------------------------------------------- #
# Heavy-tailed, OUT-OF-SCOPE control
# --------------------------------------------------------------------------- #
def _pareto_2(alpha: float = 2.0) -> Distribution:
    def sampler(n, gen):
        return (1 - _u(n, gen)).pow(-1 / alpha)               # Pareto, support [1, inf)
    def tilted(n, theta, gen):
        return (1 - _u(n, gen)).pow(-1 / (alpha - theta))     # weight x^theta -> Pareto(alpha - theta)
    def log_mgf(th):                                          # log E[X^th], finite iff th < alpha
        return math.inf if th >= alpha else math.log(alpha) - math.log(alpha - th)
    return Distribution("pareto_2", f"Pareto(alpha={alpha:g}) [out-of-scope control]",
                        "heavy_out_of_scope", 1, sampler,
                        lambda x, th: th * torch.log(x), log_mgf, tilted,
                        project=torch.log, theta_M_max=alpha / 2, theta_max=alpha,
                        note="heavy-tailed (Frechet domain). g(x)=log x since E e^{theta x}=inf; "
                             "the paper's unbounded theorem does NOT cover this case")


CATALOG: dict[str, Distribution] = {
    d.name: d for d in (_beta_2_5(), _uniform(), _weibull_k3(), _exp_5(), _gaussian_1d(),
                        _pareto_2(), _gaussian_d())
}


def get(name: str) -> Distribution:
    return CATALOG[name]