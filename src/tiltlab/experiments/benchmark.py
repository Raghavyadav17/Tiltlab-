"""Head-to-head benchmark across all catalogued laws (+ the out-of-scope Pareto control)."""
from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..distributions import CATALOG
from ..metrics import Ref1D, w1_weighted, weighted_ks
from ..plotting import COLORS, LABELS, save, style
from ..tilting.empirical import weight_summary
from ..tilting.theoretical import theta_for_ratio, tilted_draws
from ..tilting.empirical import normalized_weights

ORDER = ["beta_2_5", "uniform_0_1", "weibull_k3", "gaussian_1d", "exp_5", "gaussian_d", "pareto_2"]


def run_benchmark(cfg: dict, figdir: Path, seed: int) -> dict:
    style()
    c = cfg["benchmark"]
    n, R, nref = c["n"], c["reps"], c["n_ref"]
    g = torch.Generator().manual_seed(seed)
    rows = []
    for name in ORDER:
        d = CATALOG[name]
        X = torch.stack([d.sampler(n, g) for _ in range(R)])
        for r in c["r_grid"]:
            th = theta_for_ratio(d, n, r)
            M = d.M(th)
            ref_x = d.project(tilted_draws(d, th, nref, g))
            ref = Ref1D(ref_x)
            sd = float(ref_x.std())
            s = weight_summary(d.log_tilt(X, th))
            ks, w1, ks_or = [], [], []
            for i in range(R):
                xp = d.project(X[i])
                ks.append(weighted_ks(xp, s["w"][i], ref))
                w1.append(w1_weighted(xp, s["w"][i], ref))
                orc = d.project(tilted_draws(d, th, n, g))
                ks_or.append(weighted_ks(orc, torch.ones(n, dtype=torch.float64), ref))
            rows.append({"dist": name, "out_of_scope": d.out_of_scope, "family": d.family, "n": n, "r": r,
                         "theta": th, "M": M, "ess_frac": float(s["ess_frac"].mean()), "top1": float(s["top1"].mean()),
                         "rho": float((s["ess"] * M / n).median()),
                         "ks": float(np.mean(ks)), "ks_oracle": float(np.mean(ks_or)),
                         "w1_over_sd": float(np.mean(w1)) / sd})
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for name in ORDER:
        rr = [x for x in rows if x["dist"] == name]
        kw = dict(color=COLORS[name], lw=2, marker="o", ms=3.5, ls="--" if CATALOG[name].out_of_scope else "-", label=LABELS[name])
        ax[0].plot([x["r"] for x in rr], [x["ks"] for x in rr], **kw)
        ax[1].plot([x["r"] for x in rr], [x["top1"] for x in rr], **kw)
        ax[2].plot([x["r"] for x in rr], [x["ess_frac"] for x in rr], **kw)
    rg = np.array(c["r_grid"])
    ax[0].plot(rg, np.minimum(0.87 * np.sqrt(rg), 1), color="k", ls=":", lw=1.2, label="≈ 0.87·√(M/n) guide")
    ax[0].axhline(np.mean([x["ks_oracle"] for x in rows]), color="grey", ls="-.", lw=1, label="i.i.d. oracle floor")
    ax[0].set(xscale="log", yscale="log", xlabel="M_{θ_n} / n", ylabel="KS( SNIS, exact P_θ )", title="Approximation error")
    ax[1].set(xscale="log", yscale="log", xlabel="M_{θ_n} / n", ylabel="E[max_i w_i]", title="Top-1 weight share")
    ax[2].set(xscale="log", yscale="log", xlabel="M_{θ_n} / n", ylabel="ESS / n", title="Relative effective sample size")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, fontsize=8.5)
    for a in ax:
        for v in (0.1, 10):
            a.axvline(v, color="grey", ls=":", lw=1)
    fig.suptitle(f"Benchmark at n = {n:,} ({R} reps): dashed grey = heavy-tailed out-of-scope control", fontsize=12.5)
    save(fig, figdir / "fig07_benchmark.png")
    return {"rows": rows, "table_ratios": c["table_ratios"]}


def beyond_finite_M(cfg: dict, seed: int) -> dict:
    """theta >= theta_M_max: M_theta = inf.  Measure how n/ESS grows with n for Exp(5) and Pareto(2)."""
    c = cfg["beyond_finite_M"]
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name in ["exp_5", "pareto_2"]:
        d = CATALOG[name]
        out[name] = {}
        for frac in c["fractions_of_theta_M_max"]:
            th = frac * d.theta_M_max
            meds = []
            for n in c["n_list"]:
                X = torch.stack([d.sampler(n, g) for _ in range(c["reps"])])
                meds.append(float(weight_summary(d.log_tilt(X, th))["n_over_ess"].median()))
            slope = float(np.polyfit(np.log(c["n_list"]), np.log(meds), 1)[0])
            # weights have power tail with index theta_max/theta  =>  n/ESS ~ n^{max(0, 2 theta/theta_max - 1)}
            out[name][str(frac)] = {"theta": th, "M_finite": frac < 1.0, "median_n_over_ess": meds,
                                    "fitted_growth_exponent": slope,
                                    "heuristic_exponent": max(0.0, 2 * th / d.theta_max - 1)}
    return out
