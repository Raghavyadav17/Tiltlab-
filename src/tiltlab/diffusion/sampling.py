"""A 2-D bimodal toy diffusion model (VP-SDE, epsilon-prediction MLP) in PyTorch.

The data law is a two-component isotropic Gaussian mixture, so that
(i) the exact VP score is available in closed form (``analytic_score``), and
(ii) any exponential tilt  p(x) e^{theta^T x}  is again an explicit Gaussian mixture
     (used as ground truth for evaluating weighted approximations).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

DT = torch.float64


@dataclass
class GMM2D:
    means: torch.Tensor      # (K, 2)
    weights: torch.Tensor    # (K,)
    sigma: float

    def sample(self, n: int, gen: torch.Generator) -> torch.Tensor:
        k = torch.multinomial(self.weights, n, replacement=True, generator=gen)
        return self.means[k] + self.sigma * torch.randn(n, 2, generator=gen, dtype=self.means.dtype)

    def log_mgf(self, theta: torch.Tensor) -> float:
        """log E exp(theta^T X)."""
        lw = torch.log(self.weights) + self.means @ theta + 0.5 * self.sigma ** 2 * (theta @ theta)
        return float(torch.logsumexp(lw, 0))

    def log_M(self, theta: torch.Tensor) -> float:
        return self.log_mgf(2 * theta) - 2 * self.log_mgf(theta)

    def tilted(self, theta: torch.Tensor) -> "GMM2D":
        """Exact tilted law: weights pi_k exp(theta.mu_k + s^2|theta|^2/2), means mu_k + s^2 theta."""
        lw = torch.log(self.weights) + self.means @ theta
        w = torch.softmax(lw, 0)
        return GMM2D(self.means + self.sigma ** 2 * theta, w, self.sigma)


@dataclass
class VPSchedule:
    beta_min: float = 0.1
    beta_max: float = 20.0

    def beta(self, t):
        return self.beta_min + (self.beta_max - self.beta_min) * t

    def alpha_sigma(self, t):
        ib = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t ** 2
        alpha = torch.exp(-0.5 * ib)
        return alpha, torch.sqrt(1 - alpha ** 2)


class ScoreNet(nn.Module):
    """epsilon_phi(x, t); score(x, t) = -epsilon_phi / sigma_t."""

    def __init__(self, hidden: int = 128, n_freq: int = 8, schedule: VPSchedule | None = None):
        super().__init__()
        self.schedule = schedule or VPSchedule()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq) * math.pi)
        self.net = nn.Sequential(nn.Linear(2 + 2 * n_freq, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def eps(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ang = t[:, None] * self.freqs[None]
        return self.net(torch.cat([x, torch.sin(ang), torch.cos(ang)], -1))

    @torch.no_grad()
    def score(self, x: torch.Tensor, t: float) -> torch.Tensor:
        tt = torch.full((x.shape[0],), t, dtype=x.dtype)
        _, sig = self.schedule.alpha_sigma(torch.tensor(t, dtype=x.dtype))
        return -self.eps(x, tt) / sig


def analytic_score(gmm: GMM2D, x: torch.Tensor, t: float, sch: VPSchedule | None = None) -> torch.Tensor:
    """Exact score of the VP-noised mixture p_t(x) (components N(alpha mu_k, (alpha^2 s^2 + sigma_t^2) I))."""
    sch = sch or VPSchedule()
    a, s = sch.alpha_sigma(torch.tensor(t, dtype=x.dtype))
    v = a ** 2 * gmm.sigma ** 2 + s ** 2
    diff = x[:, None, :] - a * gmm.means[None].to(x.dtype)           # (n, K, 2)
    logp = torch.log(gmm.weights)[None].to(x.dtype) - 0.5 * (diff ** 2).sum(-1) / v
    r = torch.softmax(logp, dim=1)
    return -(r[..., None] * diff).sum(1) / v


def train_score_net(gmm: GMM2D, steps: int = 4000, batch: int = 1024, lr: float = 2e-3, seed: int = 0,
                    hidden: int = 128, schedule: VPSchedule | None = None, t_min: float = 1e-3) -> ScoreNet:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    sch = schedule or VPSchedule()
    net = ScoreNet(hidden, schedule=sch).float()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x0 = gmm.sample(batch, gen).float()
        t = t_min + (1 - t_min) * torch.rand(batch, generator=gen)
        a, s = sch.alpha_sigma(t)
        eps = torch.randn(batch, 2, generator=gen)
        xt = a[:, None] * x0 + s[:, None] * eps
        loss = ((net.eps(xt, t) - eps) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.double().eval()
    return net


@torch.no_grad()
def reverse_sample(score_fn, n: int, gen: torch.Generator, steps: int = 300, t_min: float = 1e-3,
                   schedule: VPSchedule | None = None) -> torch.Tensor:
    """Euler-Maruyama discretisation of the reverse VP-SDE; ``score_fn(x, t) -> (n,2)``."""
    sch = schedule or VPSchedule()
    x = torch.randn(n, 2, generator=gen, dtype=DT)
    ts = torch.linspace(1.0, t_min, steps + 1, dtype=DT)
    for i in range(steps):
        t, dt = float(ts[i]), float(ts[i] - ts[i + 1])
        b = float(sch.beta(t))
        x = x + (0.5 * b * x + b * score_fn(x, t)) * dt + math.sqrt(b * dt) * torch.randn(n, 2, generator=gen, dtype=DT)
    return x
