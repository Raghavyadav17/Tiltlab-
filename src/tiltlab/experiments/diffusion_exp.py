"""Diffusion experiment: SNIS vs adaptive SMC tempering for reward tilts of a toy diffusion sampler."""
from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..diffusion import (GMM2D, adaptive_smc_tempering, mode_mass, reverse_sample, tilted_reference, train_score_net)
from ..diffusion.sampling import analytic_score
from ..metrics import Ref1D, sliced_w1, weighted_ks
from ..plotting import save, style
from ..tilting.empirical import normalized_weights, ess, systematic_resample

DT = torch.float64


def run_diffusion(cfg: dict, figdir: Path) -> dict:
    style()
    t_start = time.time()
    g = torch.Generator().manual_seed(cfg["seed"])
    gc = cfg["gmm"]
    gmm = GMM2D(torch.tensor(gc["means"], dtype=DT), torch.tensor(gc["weights"], dtype=DT), gc["sigma"])
    net = train_score_net(gmm, seed=cfg["seed"], **cfg["train"])
    n, R, nref = cfg["n"], cfg["reps"], cfg["n_ref"]
    X = reverse_sample(lambda x, t: net.score(x, t), n * R, g, **cfg["sampler"]).reshape(R, n, 2)
    sc = cfg["smc"]
    score_fn = lambda x: net.score(x, sc["score_t"])
    e1 = torch.tensor([1.0, 0.0], dtype=DT)
    rows, scatter = [], {}
    for s in cfg["thetas"]:
        theta = s * e1
        ref = tilted_reference(gmm, theta, nref, g)
        ref_x1 = Ref1D(ref[:, 0])
        true_mass = float(gmm.tilted(theta).weights[1])
        logM = gmm.log_M(theta) if s > 0 else 0.0
        acc = {k: [] for k in ["ess_frac", "top1", "ks_snis", "ks_smc", "sw_snis", "sw_smc", "mm_snis", "mm_smc", "stages"]}
        for i in range(R):
            x = X[i]
            w = normalized_weights(x @ theta)
            acc["ess_frac"].append(float(ess(w)) / n); acc["top1"].append(float(w.max()))
            acc["ks_snis"].append(weighted_ks(x[:, 0], w, ref_x1))
            gg = torch.Generator().manual_seed(1000 + i)
            acc["sw_snis"].append(sliced_w1(x, w, ref[:2000], 32, gg))
            acc["mm_snis"].append(abs(mode_mass(x, gmm, w) - true_mass))
            xs, info = adaptive_smc_tempering(x, theta, score_fn, g, sc["ess_target"], sc["n_moves"], sc["step"])
            u = torch.full((n,), 1.0 / n, dtype=DT)
            acc["ks_smc"].append(weighted_ks(xs[:, 0], u, ref_x1))
            gg = torch.Generator().manual_seed(1000 + i)
            acc["sw_smc"].append(sliced_w1(xs, u, ref[:2000], 32, gg))
            acc["mm_smc"].append(abs(mode_mass(xs, gmm) - true_mass))
            acc["stages"].append(info["stages"])
            if s == cfg["scatter_theta"] and i == 0:
                scatter = {"base": x, "ref": ref[:n], "w": w, "smc": xs, "theta": s, "ess_snis": float(ess(w))}
        row = {"theta": s, "M": math.exp(logM), "M_over_n": math.exp(logM) / n, "true_mass_B": true_mass}
        row.update({k: float(np.mean(v)) for k, v in acc.items()})
        row["score_evals_extra_smc"] = row["stages"] * sc["n_moves"]
        rows.append(row)
    # --- ablation at the strongest tilt: where does SMC's residual error come from?
    ab = cfg["ablation"]
    theta = ab["theta"] * e1
    ref_x1 = Ref1D(tilted_reference(gmm, theta, nref, g)[:, 0])
    variants = {"learned score, 5 moves (default)": (score_fn, sc["n_moves"]),
                f"learned score, {ab['n_moves_long']} moves": (score_fn, ab["n_moves_long"]),
                f"analytic score, {ab['n_moves_long']} moves": (lambda x: analytic_score(gmm, x, sc["score_t"]), ab["n_moves_long"])}
    ablation = {}
    for k, (fn, nm) in variants.items():
        ks = []
        for i in range(R):
            xs, _ = adaptive_smc_tempering(X[i], theta, fn, g, sc["ess_target"], nm, sc["step"])
            ks.append(weighted_ks(xs[:, 0], torch.full((n,), 1.0 / n, dtype=DT), ref_x1))
        ablation[k] = float(np.mean(ks))
    # --- figures
    sx = scatter
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), sharex=True, sharey=True)
    lim = (-4.2, 6.5), (-3.2, 3.5)
    ax[0].scatter(*sx["base"].T.numpy(), s=3, c="#555", alpha=.5); ax[0].set_title("diffusion samples X_i  (θ = 0)")
    ax[1].scatter(*sx["ref"].T.numpy(), s=3, c="#009E73", alpha=.5); ax[1].set_title(f"exact tilted law, θ = ({sx['theta']:g}, 0)")
    ax[2].scatter(*sx["base"].T.numpy(), s=1 + 6000 * sx["w"].numpy(), c="#D55E00", alpha=.6)
    ax[2].set_title(f"SNIS: marker ∝ weight  (ESS = {sx['ess_snis']:.1f} of {n})")
    ax[3].scatter(*sx["smc"].T.numpy(), s=3, c="#0072B2", alpha=.5); ax[3].set_title("adaptive SMC tempering (resample + Langevin)")
    for a in ax:
        a.set(xlim=lim[0], ylim=lim[1], xlabel="x₁"); a.set_aspect("equal")
    ax[0].set_ylabel("x₂")
    save(fig, figdir / "fig08_diffusion_scatter.png")

    th = np.array([r["theta"] for r in rows])
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    ax[0].semilogy(th, [r["M_over_n"] for r in rows], "k-o", ms=4, label="exact M_θ / n")
    ax[0].semilogy(th, [r["ess_frac"] for r in rows], color="#D55E00", marker="o", ms=4, label="SNIS ESS / n")
    ax[0].axhline(1, color="grey", lw=1); ax[0].set(xlabel="tilt strength θ (along x₁)", title="difficulty vs. effective sample size"); ax[0].legend()
    for a, k, t in [(ax[1], "ks", "KS along x₁ (↓)"), (ax[2], "sw", "sliced W₁ in 2-D (↓)"), (ax[3], "mm", "|mass error| on rare mode (↓)")]:
        a.plot(th, [r[k + "_snis"] for r in rows], color="#D55E00", marker="o", ms=4, lw=2, label="SNIS")
        a.plot(th, [r[k + "_smc"] for r in rows], color="#0072B2", marker="s", ms=4, lw=2, label="SMC tempering")
        a.set(xlabel="tilt strength θ", title=t); a.legend()
    fig.suptitle(f"Toy diffusion, n = {n:,} particles, {R} reps; error floor at θ=0 = diffusion-model + Langevin error", fontsize=12)
    save(fig, figdir / "fig09_diffusion_snis_vs_smc.png")
    return {"rows": rows, "ablation_ks_at_theta": {"theta": ab["theta"], **ablation}, "runtime_sec": time.time() - t_start,
            "caveat": "SMC uses a learned (approximate) score for ULA moves; both methods inherit the diffusion model's own error (see θ=0 row)."}
