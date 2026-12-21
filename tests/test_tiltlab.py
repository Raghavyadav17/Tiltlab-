import math

import pytest
import torch
from scipy import integrate

from tiltlab.diffusion import GMM2D, adaptive_smc_tempering
from tiltlab.diffusion.sampling import analytic_score
from tiltlab.distributions import CATALOG
from tiltlab.metrics import Ref1D, w1_weighted, weighted_ks
from tiltlab.tilting import (ess, normalized_weights, snis_probability, solve_theta, systematic_resample,
                             theta_for_ratio, tilted_draws, top1_share)

DT = torch.float64


def gen(s=0):
    return torch.Generator().manual_seed(s)


def test_weights_normalise_and_never_overflow():
    logw = torch.tensor([1e4, 1e4 - 1, -1e4, 0.0], dtype=DT)          # exp(1e4) would overflow
    w = normalized_weights(logw)
    assert torch.isfinite(w).all() and abs(float(w.sum()) - 1) < 1e-12
    assert float(w[2]) == 0.0
    x = torch.rand(1000, generator=gen(), dtype=DT)
    w = normalized_weights(1e6 * (x - 1))
    assert abs(float(w.sum()) - 1) < 1e-12 and 1 <= float(ess(w)) <= 1000


def test_shift_invariance():
    g = gen(1)
    logw = torch.randn(500, generator=g, dtype=DT) * 5
    w1, w2 = normalized_weights(logw), normalized_weights(logw + 1234.5)
    assert torch.allclose(w1, w2, atol=1e-12)
    mask = torch.rand(500, generator=g) < 0.3
    assert abs(float(snis_probability(logw, mask)) - float(snis_probability(logw - 99.0, mask))) < 1e-12
    assert abs(float(snis_probability(logw, mask)) - float(w1[mask].sum())) < 1e-12
    assert float(snis_probability(logw, torch.zeros(500, dtype=torch.bool))) == 0.0


def test_snis_probability_matches_target_for_gaussian():
    d = CATALOG["gaussian_1d"]
    g = gen(2)
    x = d.sampler(400_000, g)
    p = float(snis_probability(d.log_tilt(x, 1.0), x > 1.0))          # tilted law N(1,1): P(X>1)=1/2
    assert abs(p - 0.5) < 0.01


def test_systematic_resampling_counts():
    g = gen(3)
    w = torch.softmax(torch.randn(50, generator=g, dtype=DT) * 2, 0)
    idx = systematic_resample(w, g)
    assert idx.shape == (50,)
    counts = torch.bincount(idx, minlength=50).to(DT)
    assert torch.all(counts >= torch.floor(50 * w) - 1e-9) and torch.all(counts <= torch.ceil(50 * w) + 1e-9)
    # unbiased: expected counts n*w
    tot = sum(torch.bincount(systematic_resample(w, g), minlength=50).to(DT) for _ in range(2000)) / 2000
    assert torch.allclose(tot, 50 * w, atol=0.15)
    one_hot = torch.zeros(10, dtype=DT); one_hot[4] = 1.0
    assert torch.all(systematic_resample(one_hot, g) == 4)


@pytest.mark.parametrize("name", ["uniform_0_1", "beta_2_5", "weibull_k3"])
def test_bounded_logM_and_asymptote(name):
    d = CATALOG[name]
    th = 200.0
    assert abs(d.asymptotic_M(th) / d.M(th) - 1) < 0.05
    assert d.M(1e-6) == pytest.approx(1.0, abs=1e-4)


def test_beta_quadrature_matches_scipy():
    d = CATALOG["beta_2_5"]
    f = lambda x: 30 * x * (1 - x) ** 4
    th = 7.0
    i1 = integrate.quad(lambda x: f(x) * math.exp(th * (x - 1)), 0, 1)[0]
    i2 = integrate.quad(lambda x: f(x) * math.exp(2 * th * (x - 1)), 0, 1)[0]
    assert d.log_M(th) == pytest.approx(math.log(i2) - 2 * math.log(i1), abs=1e-6)


def test_closed_form_M():
    assert CATALOG["gaussian_1d"].log_M(1.7) == pytest.approx(1.7 ** 2)
    lam, th = 5.0, 1.3
    assert CATALOG["exp_5"].M(th) == pytest.approx((lam - th) ** 2 / (lam * (lam - 2 * th)))
    assert CATALOG["exp_5"].M(2.5) == math.inf
    assert CATALOG["pareto_2"].out_of_scope and not CATALOG["exp_5"].out_of_scope


def test_solver_roundtrip_and_ess_relation():
    for name in ["beta_2_5", "gaussian_1d", "exp_5"]:
        d = CATALOG[name]
        th = theta_for_ratio(d, 10_000, 0.5)
        assert d.M(th) == pytest.approx(5000, rel=1e-6)
    d = CATALOG["uniform_0_1"]
    n, th = 20_000, solve_theta(d, math.log(50.0))
    g = gen(4)
    vals = [float(n / ess(normalized_weights(d.log_tilt(d.sampler(n, g), th)))) for _ in range(30)]
    assert sum(vals) / len(vals) == pytest.approx(50.0, rel=0.1)         # n/ESS ~ M_theta


def test_tilted_reference_draws_are_consistent_with_snis():
    g = gen(5)
    for name in ["beta_2_5", "uniform_0_1", "weibull_k3", "exp_5"]:
        d = CATALOG[name]
        th = theta_for_ratio(d, 20_000, 0.001)
        ref = Ref1D(tilted_draws(d, th, 100_000, g))
        x = d.sampler(20_000, g)
        w = normalized_weights(d.log_tilt(x, th))
        assert weighted_ks(x, w, ref) < 0.08, name
        assert w1_weighted(x, w, ref) >= 0


def test_ks_basic():
    g = gen(6)
    a = torch.randn(5000, generator=g, dtype=DT)
    assert weighted_ks(a, torch.ones(5000, dtype=DT), Ref1D(torch.randn(50000, generator=g, dtype=DT))) < 0.03
    assert weighted_ks(a, torch.ones(5000, dtype=DT), Ref1D(a + 3)) == pytest.approx(0.8664, abs=0.02)   # 2*Phi(1.5)-1


def test_collapse_regime_top1():
    d = CATALOG["beta_2_5"]
    n = 5000
    th = theta_for_ratio(d, n, 500.0)
    x = d.sampler(n, gen(7))
    assert float(top1_share(normalized_weights(d.log_tilt(x, th)))) > 0.5


def test_smc_smoke():
    g = gen(8)
    gmm = GMM2D(torch.tensor([[-2., -1.], [2., 1.]], dtype=DT), torch.tensor([0.7, 0.3], dtype=DT), 0.5)
    x0 = gmm.sample(1000, g)
    theta = torch.tensor([3.0, 0.0], dtype=DT)
    xs, info = adaptive_smc_tempering(x0, theta, lambda x: analytic_score(gmm, x, 1e-3), g, 0.5, 5, 0.02)
    assert xs.shape == x0.shape and torch.isfinite(xs).all()
    assert info["temps"][-1] == 1.0 and info["stages"] >= 2 and min(info["ess_frac"]) >= 0.49
    ref = gmm.tilted(theta).sample(5000, g)
    assert abs(float(xs[:, 0].mean()) - float(ref[:, 0].mean())) < 0.25     # SMC reaches the tilted mean
    assert float(x0[:, 0].mean()) < float(xs[:, 0].mean()) - 1.0


def test_paper_theorem4_constant():
    """Thm 4 of the paper: (1 - F(M - 1/theta)) * M_theta -> 2^-alpha / Gamma(1+alpha)."""
    from scipy import stats
    from scipy.special import gamma
    d = CATALOG["beta_2_5"]
    th = 2e4
    lim = 2 ** -5 / gamma(6)
    assert stats.beta(2, 5).sf(1 - 1 / th) * d.M(th) == pytest.approx(lim, rel=0.01)
    u = CATALOG["uniform_0_1"]
    assert (1 / th) * u.M(th) == pytest.approx(2 ** -1 / gamma(2), rel=1e-3)


def test_paper_exp_example_M_is_order_sqrt_n():
    """Paper Sec. 3 example: Exp(1), theta_n = 1/2 - n^{-1/2}  =>  M = Theta(sqrt n).  Same law family, rate 5 here."""
    d = CATALOG["exp_5"]
    lam = 5.0
    for n in (10 ** 4, 10 ** 6):
        th = lam / 2 - lam / 2 * n ** -0.5
        assert d.M(th) / math.sqrt(n) == pytest.approx(0.25, rel=0.05)   # M ~ lam/(8 delta) = sqrt(n)/4