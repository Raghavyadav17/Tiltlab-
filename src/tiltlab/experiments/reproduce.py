"""Reproduce the paper's qualitative claims: M_theta growth, ESS ~ n/M, three regimes,
Gamma(alpha,1) rescaled limit (bounded), Poisson-random-measure critical regime, Weibull collapse."""
from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from scipy.special import gamma as Gamma

from ..distributions import CATALOG
from ..plotting import COLORS, LABELS, N_COLORS, save, style
from ..tilting.empirical import normalized_weights, weight_summary
from ..tilting.theoretical import solve_theta, theta_for_ratio, tilted_draws

DT = torch.float64


def _gen(seed):
    return torch.Generator().manual_seed(int(seed))


# --------------------------------------------------------------------------- #
# Fig 1: growth of M_theta and theta_n
# --------------------------------------------------------------------------- #
def scaling_figure(figdir: Path) -> dict:
    style()
    out = {"theta_n_slopes": {}, "M_asymptote_rel_err_at_theta_300": {}}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    th = np.logspace(-1, 3.2, 60)
    for name in ["beta_2_5", "uniform_0_1", "weibull_k3"]:
        d = CATALOG[name]
        ax[0].loglog(th, [d.M(t) for t in th], color=COLORS[name], lw=2, label=LABELS[name])
        ax[0].loglog(th[th > 3], [d.asymptotic_M(t) for t in th[th > 3]], color=COLORS[name], ls=":", lw=1.3)
        out["M_asymptote_rel_err_at_theta_300"][name] = abs(d.asymptotic_M(300.0) / d.M(300.0) - 1)
    ax[0].set(xlabel="θ", ylabel="M_θ", title="Bounded (Weibull regime): M_θ ≈ θ^α / (cΓ(α)2^α)  — polynomial",
              ylim=(0.9, 1e12))
    ax[0].legend(loc="upper left")
    th2 = np.linspace(0, 4.0, 400)
    for name in ["gaussian_1d", "exp_5", "pareto_2"]:
        d = CATALOG[name]
        vals = np.array([d.M(t) if t < d.theta_M_max else np.nan for t in th2])
        ax[1].semilogy(th2, vals, color=COLORS[name], lw=2, ls="--" if d.out_of_scope else "-", label=LABELS[name])
        if math.isfinite(d.theta_M_max):
            ax[1].axvline(d.theta_M_max, color=COLORS[name], ls=":", lw=1)
    ax[1].set(xlabel="θ", ylabel="M_θ", ylim=(0.9, 1e7), title="Unbounded: M_θ=e^{θ²} (Gauss); diverges at θ=λ/2 (Exp, Pareto)")
    ax[1].legend(loc="upper left")
    ns = np.logspace(2, 7, 26)
    for name in ["beta_2_5", "uniform_0_1", "weibull_k3", "gaussian_1d", "exp_5", "pareto_2"]:
        d = CATALOG[name]
        tn = np.array([theta_for_ratio(d, int(n), 1.0) for n in ns])
        ax[2].loglog(ns, tn, color=COLORS[name], lw=2, ls="--" if d.out_of_scope else "-", label=LABELS[name])
        if d.alpha:
            sl = np.polyfit(np.log(ns[10:]), np.log(tn[10:]), 1)[0]
            out["theta_n_slopes"][name] = {"fitted": float(sl), "expected_1_over_alpha": 1 / d.alpha}
    out["theta_n_gaussian_vs_sqrt_log_n"] = [float(theta_for_ratio(CATALOG["gaussian_1d"], int(n), 1.0) / math.sqrt(math.log(n)))
                                              for n in (1e3, 1e5, 1e7)]
    ax[2].set(xlabel="n", ylabel="θ_n  (solves M_θ = n)", title="Tilt strength that exactly saturates n samples")
    ax[2].legend(loc="center right", fontsize=8)
    save(fig, figdir / "fig01_M_growth.png")
    return out


# --------------------------------------------------------------------------- #
# Fig 2: n/ESS vs exact M_theta
# --------------------------------------------------------------------------- #
def ess_check_figure(cfg_u: dict, figdir: Path, seed: int) -> dict:
    style()
    c = cfg_u["ess_check"]
    n, reps = c["n"], c["reps"]
    g = _gen(seed)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    lo, hi = 1.0, 3e6
    ax.plot([lo, hi], [lo, hi], color="k", lw=1, label="n/ESS = M_θ  (theory)")
    ax.axhline(n, color="k", ls="--", lw=1)
    ax.text(1.5, n * 1.15, f"n/ESS ≤ n = {n}  (ESS ≥ 1)", fontsize=8)
    out = {}
    for name in ["beta_2_5", "uniform_0_1", "weibull_k3", "gaussian_1d", "exp_5", "gaussian_d", "pareto_2"]:
        d = CATALOG[name]
        X = torch.stack([d.sampler(n, g) for _ in range(reps)])
        Ms, med, q10, q90, mean = [], [], [], [], []
        for lm in c["log10_M"]:
            th = solve_theta(d, lm * math.log(10))
            nov = weight_summary(d.log_tilt(X, th))["n_over_ess"]
            Ms.append(10 ** lm); med.append(float(nov.median()))
            q10.append(float(nov.quantile(0.1))); q90.append(float(nov.quantile(0.9))); mean.append(float(nov.mean()))
        ls = "--" if d.out_of_scope else "-"
        ax.errorbar(Ms, med, yerr=[np.array(med) - q10, np.array(q90) - med], color=COLORS[name], ls=ls,
                    marker="o", ms=4, lw=1.4, capsize=2, label=LABELS[name])
        small = [i for i, m in enumerate(Ms) if m <= 0.01 * n]
        out[name] = {"M": Ms, "median_n_over_ess": med, "mean_n_over_ess": mean,
                     "median_ratio_to_M_for_M_le_n_over_100": float(np.median([med[i] / Ms[i] for i in small]))}
    ax.set(xscale="log", yscale="log", xlabel="exact M_θ (quadrature / closed form)", ylabel="empirical n/ESS = n·Σw²  (median, 10–90%)",
           title=f"ESS ≈ n/M_θ until M_θ ~ n   (n = {n:,}, {reps} reps)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, figdir / "fig02_ess_vs_M.png")
    return out


# --------------------------------------------------------------------------- #
# Regime scan + Poisson-random-measure limit
# --------------------------------------------------------------------------- #
def regime_scan(dist_name: str, cfg: dict, gen) -> dict:
    d = CATALOG[dist_name]
    res = {}
    for n in cfg["n_list"]:
        R = cfg["reps"][n]
        X = torch.stack([d.sampler(n, gen) for _ in range(R)])
        rows = []
        for r in cfg["r_grid"]:
            if r * n < 1.5:
                rows.append(None); continue
            th = theta_for_ratio(d, n, r)
            s = weight_summary(d.log_tilt(X, th))
            ratio = d.M(th) / n
            rows.append({"r": r, "theta": th, "M_over_n": ratio,
                         "top1_mean": float(s["top1"].mean()), "top1_q10": float(s["top1"].quantile(.1)),
                         "top1_q90": float(s["top1"].quantile(.9)),
                         "rho_median": float((s["ess"] * d.M(th) / n).median()),
                         "ess_frac_mean": float(s["ess_frac"].mean())})
        res[n] = rows
    return res


def ppp_limit(alpha: float, r: float, gen, t_cap_points=200000, max_elems=4e7, return_samples=False):
    """Poisson random measure limit: points T_k = 2 (G_k r Γ(α+1))^{1/α},  G_k = k-th unit-Poisson arrival;
    weights e^{-T_k}.  (mean measure of [0,t]  =  (t/2)^α / (r Γ(α+1)).)"""
    g1 = Gamma(alpha + 1)
    K = int(min(max(300, 15.0 ** alpha / (r * g1) * 1.05 + 200), t_cap_points))
    n_sim = int(max(16, min(400, max_elems // K)))
    G = torch.cumsum(-torch.log(torch.rand(n_sim, K, generator=gen, dtype=DT)), dim=1)
    T = 2.0 * (G * r * g1).pow(1 / alpha)
    w = normalized_weights(-T)
    top1 = w.max(-1).values
    ess = 1.0 / (w * w).sum(-1)
    out = {"top1_mean": float(top1.mean()), "rho_median": float((ess * r).median()), "n_sim": n_sim}
    if return_samples:
        out["T"], out["w"] = T, w
    return out


def regime_figures(dist_names, cfg, figdir: Path, fname: str, title: str, seed: int, with_ppp: bool) -> dict:
    style()
    gen = _gen(seed)
    fig, ax = plt.subplots(2, len(dist_names), figsize=(5.2 * len(dist_names), 8.2), squeeze=False)
    out = {}
    for j, name in enumerate(dist_names):
        d = CATALOG[name]
        res = regime_scan(name, cfg, gen)
        out[name] = {str(n): [r for r in rows if r] for n, rows in res.items()}
        for k, (n, rows) in enumerate(res.items()):
            rr = [r for r in rows if r]
            x = [r["M_over_n"] for r in rr]
            ax[0, j].plot(x, [r["top1_mean"] for r in rr], color=N_COLORS[k], marker="o", ms=3.5, lw=1.5,
                          label=f"n = {n:,}")
            ax[1, j].plot(x, [r["rho_median"] for r in rr], color=N_COLORS[k], marker="o", ms=3.5, lw=1.5)
        if with_ppp and d.alpha:
            rs = [r for r in cfg["r_grid"] if r >= cfg["ppp"]["r_min"]]
            pp = [ppp_limit(d.alpha, r, gen, cfg["ppp"]["t_cap_points"], cfg["ppp"]["max_elems"]) for r in rs]
            ax[0, j].plot(rs, [p["top1_mean"] for p in pp], "r--", lw=2, label="PPP limit")
            ax[1, j].plot(rs, [p["rho_median"] for p in pp], "r--", lw=2)
            out[name]["ppp"] = {"r": rs, "top1_mean": [p["top1_mean"] for p in pp],
                                "rho_median": [p["rho_median"] for p in pp]}
            # max deviation between largest-n curve and PPP (top-1 share)
            big = str(max(cfg["n_list"]))
            fin = {r["r"]: r["top1_mean"] for r in out[name][big]}
            out[name]["max_abs_top1_gap_vs_ppp_at_largest_n"] = float(max(abs(fin[r] - p["top1_mean"]) for r, p in zip(rs, pp) if r in fin))
        ax[0, j].set(xscale="log", yscale="log", title=LABELS[name], ylabel="E[ max_i w_i ]  (top-1 weight share)" if j == 0 else "")
        ax[1, j].set(xscale="log", yscale="log", xlabel="M_{θ_n} / n", ylabel="median ESS · M_θ / n" if j == 0 else "")
        for a in ax[:, j]:
            for v in (0.1, 10):
                a.axvline(v, color="grey", ls=":", lw=1)
        ax[1, j].axhline(1, color="grey", lw=1)
        ax[0, j].legend(loc="lower right", fontsize=8)
        if d.out_of_scope:
            for a in ax[:, j]:
                a.set_facecolor("#f3f3f3")
    fig.suptitle(title, fontsize=13)
    save(fig, figdir / fname)
    return out


# --------------------------------------------------------------------------- #
# Fig 5: Gamma(alpha, 1) rescaled limit
# --------------------------------------------------------------------------- #
def gamma_limit_figure(cfg_b: dict, figdir: Path, seed: int) -> dict:
    style()
    c = cfg_b["gamma_limit"]
    g = _gen(seed)
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
    out = {}
    beta = CATALOG["beta_2_5"]
    tt = np.linspace(0, 16, 400)
    ax[0].plot(tt, stats.gamma(5).pdf(tt), "k-", lw=2.5, label="Gamma(5,1)")
    for th, col in zip(c["hist_thetas"], ["#9ecae1", "#4292c6", "#08306b"]):
        T = (1.0 - tilted_draws(beta, th, c["n_draws"], g)).numpy() * th
        ax[0].hist(T, bins=120, range=(0, 16), density=True, histtype="step", color=col, lw=1.6, label=f"θ(1−X_θ), θ={th}")
    ax[0].set(xlabel="t", ylabel="density", title="Beta(2,5): θ(1 − X_θ) → Gamma(5,1)")
    ax[0].legend()
    out["ks_to_gamma"] = {}
    for name in ["beta_2_5", "uniform_0_1", "weibull_k3"]:
        d = CATALOG[name]
        ks = []
        for th in c["thetas"]:
            T = (d.sup - tilted_draws(d, th, c["n_draws"], g)).numpy() * th
            ks.append(stats.kstest(T, "gamma", args=(d.alpha,)).statistic)
        ax[1].loglog(c["thetas"], ks, color=COLORS[name], marker="o", lw=1.8, label=f"{LABELS[name]} → Gamma({d.alpha:g},1)")
        out["ks_to_gamma"][name] = {"thetas": c["thetas"], "ks": [float(k) for k in ks]}
    ax[1].axhline(0.87 / math.sqrt(c["n_draws"]), color="grey", ls="--", lw=1)
    ax[1].text(2.2, 0.87 / math.sqrt(c["n_draws"]) * 1.15, "Monte-Carlo floor (0.87/√n)", fontsize=8, color="grey")
    ax[1].set(xlabel="θ", ylabel="KS( θ(sup − X_θ), Gamma(α,1) )", title="Convergence of the rescaled tilted law")
    ax[1].legend(fontsize=8)
    # collapse onto Gamma for Uniform: exact check  X_theta -> Exp(1)
    d = CATALOG["weibull_k3"]
    T = (0 - tilted_draws(d, 50.0, c["n_draws"], g)).numpy() * 50.0
    ax[2].plot(tt, stats.gamma(3).pdf(tt), "k-", lw=2.5, label="Gamma(3,1)")
    ax[2].hist(T, bins=120, range=(0, 16), density=True, histtype="step", color=COLORS["weibull_k3"], lw=1.8, label="reversed Weibull(3), θ=50")
    T = (1 - tilted_draws(CATALOG["uniform_0_1"], 50.0, c["n_draws"], g)).numpy() * 50.0
    ax[2].plot(tt, stats.gamma(1).pdf(tt), "k--", lw=2, label="Gamma(1,1)=Exp(1)")
    ax[2].hist(T, bins=120, range=(0, 16), density=True, histtype="step", color=COLORS["uniform_0_1"], lw=1.8, label="Uniform(0,1), θ=50")
    ax[2].set(xlabel="t", title="Same limit family, α=3 and α=1")
    ax[2].legend()
    save(fig, figdir / "fig05_gamma_limit.png")
    return out


# --------------------------------------------------------------------------- #
# Fig 6: three regimes for Beta(2,5)
# --------------------------------------------------------------------------- #
def _pooled_cdf(T, w, grid):
    T = T.flatten(); w = w.flatten()
    order = torch.argsort(T)
    cw = torch.cumsum(w[order], 0) / w.sum()
    idx = torch.searchsorted(T[order], torch.as_tensor(grid, dtype=DT), right=True)
    return torch.cat([torch.zeros(1, dtype=DT), cw])[idx].numpy()


def regimes_demo_figure(cfg_b: dict, figdir: Path, seed: int) -> dict:
    style()
    c = cfg_b["regimes_demo"]
    d = CATALOG[c["dist"]]
    n, R = c["n"], c["reps"]
    g = _gen(seed)
    alpha = d.alpha
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    out = {}
    tt = np.linspace(0, 20, 500)
    grid = np.linspace(0, 40, 4000)
    X = torch.stack([d.sampler(n, g) for _ in range(R)])
    # (a) accurate, (b) critical, (c) collapse
    for k, r in enumerate(c["r_values"]):
        th = theta_for_ratio(d, n, r)
        T = th * (1.0 - X)
        w = normalized_weights(d.log_tilt(X, th))
        key = f"r={r}"
        out[key] = {"theta": th, "M_over_n": d.M(th) / n}
        if k < 2:
            ax[k].hist(T.flatten().numpy(), bins=140, range=(0, 20), weights=(w.flatten() / R / (20 / 140)).numpy(), color="#6baed6",
                       alpha=0.75, label=f"SNIS, n={n:,}, θ_n={th:.1f}")
            ax[k].plot(tt, stats.gamma(alpha).pdf(tt), "k-", lw=2.2, label="Gamma(5,1)  (target limit)")
            cdf_g = stats.gamma(alpha).cdf(grid)
            out[key]["ks_snis_vs_gamma"] = float(np.abs(_pooled_cdf(T, w, grid) - cdf_g).max())
            if k == 1:
                pp = ppp_limit(alpha, r, g, return_samples=True)
                ax[k].hist(pp["T"].flatten().numpy(), bins=140, range=(0, 20),
                           weights=(pp["w"].flatten() / pp["T"].shape[0] / (20 / 140)).numpy(), histtype="step", color="red", lw=2,
                           label="Poisson-random-measure limit")
                out[key]["ks_snis_vs_ppp"] = float(np.abs(_pooled_cdf(T, w, grid) - _pooled_cdf(pp["T"], pp["w"], grid)).max())
                out[key]["ks_ppp_vs_gamma"] = float(np.abs(_pooled_cdf(pp["T"], pp["w"], grid) - cdf_g).max())
            ax[k].set(xlabel="t = θ_n (1 − x)", ylabel="weighted density",
                      title=("accurate" if k == 0 else "critical") + f":  M/n = {d.M(th)/n:.3g}")
            ax[k].legend(fontsize=8.5)
        else:
            # weight collapse: SNIS ~ sample maximizer; rescaled by r^{1/alpha} -> Weibull
            S = (th * (1.0 - X.max(-1).values)) / (d.M(th) / n) ** (1 / alpha)
            top = w.max(-1).values
            s = np.linspace(0, 8, 400)
            c0 = Gamma(alpha + 1)
            cdf = lambda z: 1 - np.exp(-(z / 2) ** alpha / c0)
            pdf = (alpha / 2) * (s / 2) ** (alpha - 1) / c0 * np.exp(-(s / 2) ** alpha / c0)
            ax[k].hist(S.numpy(), bins=50, range=(0, 8), density=True, color="#fdae6b", alpha=0.8,
                       label=f"sample maximizer, n={n:,}")
            ax[k].plot(s, pdf, "k-", lw=2.2, label="Weibull limit")
            ax[k].set(xlabel="θ_n (1 − X_(n)) / (M/n)^{1/α}", title=f"collapse:  M/n = {d.M(th)/n:.3g},  mean top-1 weight = {float(top.mean()):.2f}")
            ax[k].legend(fontsize=8.5)
            out[key]["ks_max_vs_weibull"] = float(stats.kstest(S.numpy(), cdf).statistic)
            out[key]["mean_top1_weight"] = float(top.mean())
    save(fig, figdir / "fig06_three_regimes_beta25.png")
    return out


def theorem4_check(thetas=(10.0, 100.0, 1000.0, 10000.0)) -> dict:
    """Paper Thm 4:  (1 - F(M - 1/theta)) * M_theta  ->  2^{-alpha} / Gamma(1 + alpha)."""
    tails = {"beta_2_5": lambda t: stats.beta(2, 5).sf(1 - 1 / t),
             "uniform_0_1": lambda t: 1 / t,
             "weibull_k3": lambda t: -math.expm1(-(1 / t) ** 3)}      # P(X > -1/t), X reversed Weibull(3)
    out = {}
    for name, sf in tails.items():
        d = CATALOG[name]
        lim = 2 ** -d.alpha / Gamma(1 + d.alpha)
        out[name] = {"limit": lim, "theta": list(thetas), "ratio_to_limit": [float(sf(t) * d.M(t) / lim) for t in thetas]}
    return out


def run_reproduce(cfg_b: dict, cfg_u: dict, figdir: Path) -> dict:
    t0 = time.time()
    figdir.mkdir(exist_ok=True, parents=True)
    res = {}
    res["scaling"] = scaling_figure(figdir)
    res["theorem4"] = theorem4_check()
    res["ess_check"] = ess_check_figure(cfg_u, figdir, cfg_u["seed"])
    res["bounded_regimes"] = regime_figures(cfg_b["dists"], cfg_b["regime_scan"], figdir, "fig03_regimes_bounded.png",
                                            "Bounded (Weibull-regime) laws: curves for different n collapse onto the Poisson-random-measure limit as a function of M_{θ_n}/n",
                                            cfg_b["seed"], True)
    unb_cfg = cfg_u["regime_scan"]
    res["unbounded_regimes"] = regime_figures(cfg_u["dists"][:2] + cfg_u["control"], unb_cfg, figdir, "fig04_regimes_unbounded.png",
                                              "Unbounded light-tailed laws and the heavy-tailed OUT-OF-SCOPE control (grey)",
                                              cfg_u["seed"] + 1, False)
    res["gamma_limit"] = gamma_limit_figure(cfg_b, figdir, cfg_b["seed"] + 2)
    res["regimes_demo"] = regimes_demo_figure(cfg_b, figdir, cfg_b["seed"] + 3)
    res["runtime_sec"] = time.time() - t0
    return res
