#!/usr/bin/env python
"""Fill the <!-- BEGIN:x --> ... <!-- END:x --> blocks of README.md (and write reports/tables.md) from reports/summary.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from mathify import process_text  # noqa: E402
S = json.loads((ROOT / "reports" / "summary.json").read_text())
NAMES = {"beta_2_5": "Beta(2,5)", "uniform_0_1": "Uniform(0,1)", "weibull_k3": "Weibull k=3 (rev.)", "gaussian_1d": "N(0,1)",
         "exp_5": "Exp(5)", "gaussian_d": "N(0,I₁₀)", "pareto_2": "Pareto(2) ⚠ out-of-scope"}
f = lambda x, p=3: f"{x:.{p}g}"


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"] + ["| " + " | ".join(r) + " |" for r in rows])


def regime_table():
    rows = []
    tr = S["benchmark"]["table_ratios"]
    for name in NAMES:
        for r in tr:
            x = next(y for y in S["benchmark"]["rows"] if y["dist"] == name and abs(y["r"] - r) < 1e-12)
            lab = {0.01: "accurate", 1.0: "critical", 100.0: "collapse"}.get(r, "")
            rows.append([NAMES[name], f"{r:g} ({lab})", f(x["theta"]), f(x["M"]), f(x["ess_frac"]), f(x["top1"]), f(x["ks"]), f(x["ks_oracle"]), f(x["w1_over_sd"])])
    return md(["law", "M/n (regime)", "θ_n", "M_θ", "ESS/n", "top-1 weight", "KS(SNIS, P_θ)", "KS i.i.d. oracle", "W₁ / sd(P_θ)"], rows)


def checks_table():
    R = S["reproduce"]
    rows = []
    for k, v in R["scaling"]["theta_n_slopes"].items():
        rows.append([f"$\\theta_n \\propto n^{{1/\\alpha}}$, {NAMES[k]}", f"fitted slope {v['fitted']:.3f}", f"$1/\\alpha$ = {v['expected_1_over_alpha']:.3f}"])
    rows.append(["$\\theta_n / \\sqrt{\\log n}$, N(0,1)", f"{R['scaling']['theta_n_gaussian_vs_sqrt_log_n'][0]:.3f} (exact: M=e^θ²)", "1"])
    for k in ("beta_2_5", "uniform_0_1", "weibull_k3"):
        rows.append([f"median (n/ESS)/M_θ for M_θ ≤ n/100, {NAMES[k]}", f(R["ess_check"][k]["median_ratio_to_M_for_M_le_n_over_100"], 4), "1"])
    for k in ("gaussian_1d", "gaussian_d", "exp_5", "pareto_2"):
        rows.append([f"median (n/ESS)/M_θ for M_θ ≤ n/100, {NAMES[k]}", f(R["ess_check"][k]["median_ratio_to_M_for_M_le_n_over_100"], 3), "1  (theory) — **not met**"])
    for k, v in R["gamma_limit"]["ks_to_gamma"].items():
        rows.append([f"KS(θ(sup−X_θ), Gamma(α,1)) at θ=1000, {NAMES[k]}", f(v["ks"][-1], 3), "→ 0 (MC floor ≈ 0.002)"])
    for k, v in R["theorem4"].items():
        rows.append([f"Thm 4: (1−F(𝓜−1/θ))·M_θ / (2^−α/Γ(1+α)) at θ=10⁴, {NAMES[k]}", f(v["ratio_to_limit"][-1], 5), "1"])
    d = R["regimes_demo"]
    rows.append(["Beta(2,5), M/n=1: KS(SNIS, PPP limit) vs KS(SNIS, Gamma)", f"{d['r=1.0']['ks_snis_vs_ppp']:.3f} vs {d['r=1.0']['ks_snis_vs_gamma']:.3f}", "PPP explains the distortion"])
    rows.append(["Beta(2,5), M/n=300: KS(sample-maximizer, Weibull)", f(d["r=300.0"]["ks_max_vs_weibull"], 3), f"mean top-1 weight {d['r=300.0']['mean_top1_weight']:.2f}"])
    for k in ("beta_2_5", "uniform_0_1", "weibull_k3"):
        v = R["bounded_regimes"][k]
        ppp = dict(zip(v["ppp"]["r"], v["ppp"]["top1_mean"]))
        per_n = []
        for n in ("1000", "10000", "100000", "1000000"):
            fin = {x["r"]: x["top1_mean"] for x in v[n]}
            per_n.append(max(abs(fin[r] - p) for r, p in ppp.items() if r in fin))
        rows.append([f"max over r of abs gap, E[top-1](n) vs PPP limit, n=10³/10⁴/10⁵/10⁶, {NAMES[k]}", " / ".join(f"{g:.3f}" for g in per_n),
                     "small, no n-trend: at Monte-Carlo noise level (SE ≈ 0.3/√reps ≈ 0.015–0.06)"])
    return md(["check", "measured", "expected"], rows)


def diffusion_table():
    rows = [[f(r["theta"]), f(r["M_over_n"]), f(r["ess_frac"]), f(r["ks_snis"]), f(r["ks_smc"]), f(r["sw_snis"]), f(r["sw_smc"]), f"{r['stages']:.1f}"] for r in S["diffusion"]["rows"]]
    t = md(["θ", "M_θ/n", "SNIS ESS/n", "KS SNIS", "KS SMC", "sliced-W₁ SNIS", "sliced-W₁ SMC", "SMC stages"], rows)
    ab = S["diffusion"]["ablation_ks_at_theta"]
    t += f"\n\nAblation at θ={ab['theta']:g} (KS along x₁, mean of reps): " + "; ".join(f"{k}: **{v:.3f}**" for k, v in ab.items() if k != "theta")
    return t


def beyond_table():
    rows = []
    for name, dd in S["beyond_finite_M"].items():
        for fr, v in dd.items():
            rows.append([NAMES[name], f"{float(fr):g}·θ_M,max = {v['theta']:.3g}", "finite" if v["M_finite"] else "**∞**",
                         " → ".join(f(m, 3) for m in v["median_n_over_ess"]), f(v["fitted_growth_exponent"], 2), f(v["heuristic_exponent"], 2)])
    return md(["law", "θ", "M_θ", "median n/ESS at n=10³ → 10⁴ → 10⁵", "fitted growth exponent", "heuristic max(0, 2θ/θ_max − 1)"], rows)


BLOCKS = {"regime_table": regime_table, "checks_table": checks_table, "diffusion_table": diffusion_table, "beyond_table": beyond_table}


def main():
    tables = {k: fn() for k, fn in BLOCKS.items()}
    (ROOT / "reports" / "tables.md").write_text("\n\n".join(f"### {k}\n\n{v}" for k, v in tables.items()) + "\n")
    for fname in ("README.md", "reports/technical_report.md"):
        p = ROOT / fname
        if not p.exists():
            continue
        txt = p.read_text()
        for k, v in tables.items():
            txt = re.sub(rf"(<!-- BEGIN:{k} -->)(.*?)(<!-- END:{k} -->)", lambda m: f"{m.group(1)}\n{v}\n{m.group(3)}", txt, flags=re.S)
        p.write_text(process_text(txt))


if __name__ == "__main__":
    main()
