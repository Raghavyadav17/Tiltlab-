# TiltLab — when does a weighted empirical sample approximate an exponentially tilted law?

An independent, fully reproducible numerical study of the AISTATS 2026 paper
**"Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions"**
(Iyer, Mandal, Gupta, Gupta, Bandyopadhyay, Bassamboo, Juneja, Gupta; PMLR 300) — PDF: [paper/iyer26a.pdf](paper/iyer26a.pdf) · [full reference](#reference).
Everything below is produced by `python scripts/run_all.py` (≈3 min, CPU, float64, fixed seeds); all figures are committed in [`figures/`](figures) and all numbers in [`reports/summary.json`](reports/summary.json).

> **Disclaimer.** This is a student's *numerical* companion, not the authors' code and not a proof. It was checked against the paper: my `M_θ` asymptote reproduces **Theorem 4**'s constant `2^{-α}/Γ(1+α)` (ratio 1.0007 / 1.0000 / 1.0000 at θ=10⁴), Theorem 5 (Gamma limit) and Theorem 6 (three regimes) are tested directly, and the observed `KS ≈ 0.87·√(M/n)` is consistent with Theorems 1–2. The paper states the critical limit (Thm 6b) abstractly; the **explicit Poisson-intensity `(t/2)^α/(rΓ(α+1))` and my Weibull scaling in the collapse regime are my own derivation** (equivalent to the paper's normalisation up to a constant). Claims marked ❌ are cases where the experiment did **not** match the simple `n/M_θ` expectation at finite n.
>
> **What goes beyond the paper:** (i) a head-to-head benchmark including `N(0,I₁₀)` and a heavy-tailed control, (ii) an empirical look at Exp(λ) for `λ/2 ≤ θ < λ` (`M=∞`), which the paper flags as needing "more careful analysis", and (iii) the diffusion-model experiment in §7 (the paper lists generative models as future work).
>
> **Scope caveat.** The paper's unbounded-case theorem assumes **light tails**; heavy-tailed (Fréchet-domain) laws such as Pareto are left open. `pareto_2` is included **only as an out-of-scope control** (grey/dashed everywhere) — nothing here should be read as a claim about it being covered by the theory.

## The setting in four lines

* Target: `P(X_θ ∈ A) = E[e^{θᵀg(X)} 1_A] / E[e^{θᵀg(X)}]`. Estimator (SNIS): `Σ e^{θᵀg(Xᵢ)} 1[Xᵢ∈A] / Σ e^{θᵀg(Xᵢ)}`, implemented with log-sum-exp (never overflows, even at θ = 2·10⁶).
* Difficulty: `M_θ = E[e^{2θᵀg}] / E[e^{θᵀg}]² = 1 + cv²`. Rule of thumb: `ESS = 1/Σwᵢ² ≈ n/M_θ`.
* Regimes in `M_{θₙ}/n`: → 0 accurate · → c critical (Poisson random measure) · → ∞ collapse onto the sample maximiser (Weibull law).
* Dichotomy: bounded (Weibull regime, `f(sup−t) ~ c·t^{α−1}`) ⇒ `M_θ ≈ θ^α / (cΓ(α)2^α)` polynomial; light-tailed unbounded ⇒ much faster growth (`e^{θ²}` for Gaussians; pole at `θ=λ/2` for Exp(λ)).

## 1 · How hard is the tilt? (`M_θ` growth, and the θₙ that saturates n samples)

![M growth](figures/fig01_M_growth.png)

Left: exact `M_θ` (quadrature, dotted = asymptote) is a power law with slope α. Right: the tilt that exactly saturates n samples grows like `n^{1/α}` for bounded laws, only like `√log n` for Gaussians, and is *capped* at `λ/2` (Exp) / `1` (Pareto control).

## 2 · ESS ≈ n/M_θ — true for bounded laws, ❌ **not** for the unbounded ones

![ESS vs M](figures/fig02_ess_vs_M.png)

For the three bounded laws the empirical `n/ESS` sits on the diagonal until `M_θ ~ n/10`, then saturates below `n`. For N(0,1) it is already ~13 % low at `M_θ ≈ n/100`, and for Exp(5) and the Pareto control `n/ESS` plateaus at ≈ 2.7 **no matter how large the exact `M_θ` is**: `M_θ` is carried by events of probability ≪ 1/n that the sample never contains. So `M_θ` is the right *asymptotic* yardstick for bounded laws, but at finite n it can overstate the difficulty for unbounded ones.

## 3 · Three regimes, bounded laws: curves for all n collapse onto the Poisson-random-measure limit

![bounded regimes](figures/fig03_regimes_bounded.png)

Top-1 weight share (top) and `ESS·M/n` (bottom) versus `M_{θₙ}/n`, for n = 10³…10⁶ (blue shades) and the simulated Poisson-random-measure (PPP) limit (red dashed, intensity derived in the report, no fitted parameters). Finite-n curves overlay the PPP limit within Monte-Carlo noise (see table below); there is no systematic trend with n.

## 4 · What the three regimes look like for Beta(2,5) (α = 5)

![Beta regimes](figures/fig06_three_regimes_beta25.png)

* **accurate (`M/n=0.01`)** – weighted law of `θₙ(1−x)` ≈ Gamma(5,1) (KS 0.07, dominated by `√(M/n)` sampling error).
* **critical (`M/n=1`)** – visibly distorted (KS to Gamma 0.21) but matched by the PPP limit (KS 0.057).
* **collapse (`M/n=300`)** – SNIS is essentially the sample maximiser (mean top-1 weight 0.81); `θₙ(1−X₍ₙ₎)/(M/n)^{1/α}` follows the predicted Weibull law (KS 0.040).

### The rescaled-limit claim: `θ(sup − X_θ) → Gamma(α,1)`

![Gamma limit](figures/fig05_gamma_limit.png)

KS distance to Gamma(α,1) falls to the Monte-Carlo floor for Uniform (α=1) and reversed-Weibull (α=3) by θ≈10–50, and to 0.0024 for Beta(2,5) at θ=1000 (slower, ~1/θ).

## 5 · Unbounded light tails and the out-of-scope control

![unbounded regimes](figures/fig04_regimes_unbounded.png)

Here the clean "one-parameter `M/n`" collapse **does not hold** at the n tested: for N(0,1) the top-1 share at fixed `M/n` *decreases* with n, and for Exp(5) / Pareto(2) the finite-n estimator is essentially insensitive to `M/n` (θₙ is pinned to the pole). What does degrade Exp(5) is tilting **past** `λ/2`, where `M_θ=∞`:

<!-- BEGIN:beyond_table -->
| law | θ | M_θ | median n/ESS at n=10³ → 10⁴ → 10⁵ | fitted growth exponent | heuristic max(0, 2θ/θ_max − 1) |
|---|---|---|---|---|---|
| Exp(5) | 0.5·θ_M,max = 1.25 | finite | 1.11 → 1.12 → 1.12 | 0.0025 | 0 |
| Exp(5) | 1·θ_M,max = 2.5 | **∞** | 2.18 → 2.97 → 3.16 | 0.081 | 0 |
| Exp(5) | 1.25·θ_M,max = 3.12 | **∞** | 4.08 → 6.92 → 14.5 | 0.27 | 0.25 |
| Exp(5) | 1.5·θ_M,max = 3.75 | **∞** | 12.7 → 33.1 → 84.9 | 0.41 | 0.5 |
| Exp(5) | 1.75·θ_M,max = 4.38 | **∞** | 19.1 → 86.5 → 656 | 0.77 | 0.75 |
| Pareto(2) ⚠ out-of-scope | 0.5·θ_M,max = 0.5 | finite | 1.12 → 1.13 → 1.12 | 0.0017 | 0 |
| Pareto(2) ⚠ out-of-scope | 1·θ_M,max = 1 | **∞** | 2.17 → 2.71 → 3.86 | 0.13 | 0 |
| Pareto(2) ⚠ out-of-scope | 1.25·θ_M,max = 1.25 | **∞** | 4.6 → 7.4 → 14 | 0.24 | 0.25 |
| Pareto(2) ⚠ out-of-scope | 1.5·θ_M,max = 1.5 | **∞** | 13 → 30.2 → 91.1 | 0.42 | 0.5 |
| Pareto(2) ⚠ out-of-scope | 1.75·θ_M,max = 1.75 | **∞** | 27.9 → 104 → 323 | 0.53 | 0.75 |
<!-- END:beyond_table -->

(`n/ESS` grows roughly like `n^{max(0, 2θ/θ_max − 1)}` — a tail-index heuristic, not a theorem; exponents are noisy fits over 3 values of n.) Pareto behaves identically to Exp in this experiment, which is **not** evidence the theory covers it.

## 6 · Head-to-head benchmark (n = 10⁴, 30 reps)

![benchmark](figures/fig07_benchmark.png)

<!-- BEGIN:regime_table -->
| law | M/n (regime) | θ_n | M_θ | ESS/n | top-1 weight | KS(SNIS, P_θ) | KS i.i.d. oracle | W₁ / sd(P_θ) |
|---|---|---|---|---|---|---|---|---|
| Beta(2,5) | 0.01 (accurate) | 16.8 | 100 | 0.0108 | 0.0499 | 0.0889 | 0.00837 | 0.0867 |
| Beta(2,5) | 1 (critical) | 45.4 | 1e+04 | 0.000587 | 0.394 | 0.557 | 0.00886 | 0.699 |
| Beta(2,5) | 100 (collapse) | 117 | 1e+06 | 0.000196 | 0.723 | 0.977 | 0.00836 | 3.39 |
| Uniform(0,1) | 0.01 (accurate) | 200 | 100 | 0.00993 | 0.0202 | 0.0876 | 0.00954 | 0.0732 |
| Uniform(0,1) | 1 (critical) | 2e+04 | 1e+04 | 0.000181 | 0.739 | 0.759 | 0.00979 | 1.68 |
| Uniform(0,1) | 100 (collapse) | 2e+06 | 1e+06 | 0.0001 | 1 | 0.998 | 0.00896 | 201 |
| Weibull k=3 (rev.) | 0.01 (accurate) | 16.7 | 100 | 0.0101 | 0.0426 | 0.109 | 0.00766 | 0.105 |
| Weibull k=3 (rev.) | 1 (critical) | 78.3 | 1e+04 | 0.00033 | 0.544 | 0.615 | 0.0093 | 0.798 |
| Weibull k=3 (rev.) | 100 (collapse) | 363 | 1e+06 | 0.000126 | 0.907 | 0.978 | 0.00892 | 6.48 |
| N(0,1) | 0.01 (accurate) | 2.15 | 100 | 0.0233 | 0.0534 | 0.0966 | 0.00818 | 0.148 |
| N(0,1) | 1 (critical) | 3.03 | 1e+04 | 0.00461 | 0.182 | 0.297 | 0.00929 | 0.411 |
| N(0,1) | 100 (collapse) | 3.72 | 1e+06 | 0.00202 | 0.29 | 0.507 | 0.00951 | 0.681 |
| Exp(5) | 0.01 (accurate) | 2.49 | 100 | 0.354 | 0.00815 | 0.0184 | 0.00828 | 0.0534 |
| Exp(5) | 1 (critical) | 2.5 | 1e+04 | 0.351 | 0.00823 | 0.0182 | 0.0097 | 0.0535 |
| Exp(5) | 100 (collapse) | 2.5 | 1e+06 | 0.351 | 0.00824 | 0.0176 | 0.00906 | 0.0526 |
| N(0,I₁₀) | 0.01 (accurate) | 2.15 | 100 | 0.0206 | 0.0596 | 0.0974 | 0.00926 | 0.16 |
| N(0,I₁₀) | 1 (critical) | 3.03 | 1e+04 | 0.00383 | 0.2 | 0.296 | 0.009 | 0.413 |
| N(0,I₁₀) | 100 (collapse) | 3.72 | 1e+06 | 0.00168 | 0.314 | 0.497 | 0.00869 | 0.641 |
| Pareto(2) ⚠ out-of-scope | 0.01 (accurate) | 0.997 | 100 | 0.33 | 0.00901 | 0.0182 | 0.0089 | 0.0509 |
| Pareto(2) ⚠ out-of-scope | 1 (critical) | 1 | 1e+04 | 0.327 | 0.00911 | 0.0186 | 0.00956 | 0.0514 |
| Pareto(2) ⚠ out-of-scope | 100 (collapse) | 1 | 1e+06 | 0.327 | 0.00911 | 0.0184 | 0.00908 | 0.0518 |
<!-- END:regime_table -->

Reading the table: even in the "accurate" row KS is ≈ `0.87·√(M/n)` ≈ 0.09, i.e. 10× the i.i.d. oracle floor — "accurate" means *error → 0 as `M/n → 0`*, not "negligible at 0.01". For Exp and Pareto the rows labelled critical/collapse are **not** real regimes at this n (see §2, §5). `N(0,I₁₀)` is a sanity check that the weights see only `θᵀx`, so behaviour is dimension-free and identical to the 1-D Gaussian.

## 7 · Does it matter for diffusion models? SNIS vs adaptive SMC tempering

A 2-D bimodal toy (Gaussian mixture, weights 0.7/0.3, VP-SDE, small ε-prediction MLP trained by denoising score matching, 300 reverse Euler–Maruyama steps) is reward-tilted by `e^{θx₁}` toward the *minority* mode; the exact tilted law is a Gaussian mixture, so ground truth is exact.

![scatter](figures/fig08_diffusion_scatter.png)
![snis vs smc](figures/fig09_diffusion_snis_vs_smc.png)

<!-- BEGIN:diffusion_table -->
| θ | M_θ/n | SNIS ESS/n | KS SNIS | KS SMC | sliced-W₁ SNIS | sliced-W₁ SMC | SMC stages |
|---|---|---|---|---|---|---|---|
| 0 | 0.0005 | 1 | 0.0215 | 0.0278 | 0.0513 | 0.0583 | 1.0 |
| 0.25 | 0.000645 | 0.776 | 0.0294 | 0.0347 | 0.0509 | 0.0613 | 1.0 |
| 0.5 | 0.00107 | 0.472 | 0.0306 | 0.0226 | 0.0487 | 0.0427 | 2.0 |
| 1 | 0.00197 | 0.26 | 0.0358 | 0.0248 | 0.0519 | 0.0517 | 2.0 |
| 1.5 | 0.00289 | 0.182 | 0.0447 | 0.0299 | 0.0387 | 0.0332 | 2.0 |
| 2 | 0.00452 | 0.123 | 0.0643 | 0.0421 | 0.0469 | 0.0365 | 3.0 |
| 3 | 0.0158 | 0.0503 | 0.112 | 0.0631 | 0.0735 | 0.0542 | 3.0 |
| 4 | 0.091 | 0.0222 | 0.223 | 0.119 | 0.137 | 0.0952 | 4.0 |
| 5 | 0.863 | 0.0116 | 0.384 | 0.183 | 0.212 | 0.142 | 4.0 |

Ablation at θ=5 (KS along x₁, mean of reps): learned score, 5 moves (default): **0.179**; learned score, 20 moves: **0.193**; analytic score, 20 moves: **0.022**
<!-- END:diffusion_table -->

SMC tempering (resample + 5 Langevin moves per stage, ESS-adaptive ladder) roughly halves the KS error at θ ≥ 3, **but costs 5×(stages) extra score evaluations and is not exact**: at θ=5 it still has KS ≈ 0.18 vs 0.022 with the *analytic* score, so the residual error is the learned score's error in the tilted tail (more Langevin moves did not help). The θ=0 row is the diffusion-model + Langevin error floor. This is a toy; no claim about real diffusion models.

## All checks in one table

<!-- BEGIN:checks_table -->
| check | measured | expected |
|---|---|---|
| θ_n ∝ n^(1/α), Beta(2,5) | fitted slope 0.204 | 1/α = 0.200 |
| θ_n ∝ n^(1/α), Uniform(0,1) | fitted slope 1.000 | 1/α = 1.000 |
| θ_n ∝ n^(1/α), Weibull k=3 (rev.) | fitted slope 0.333 | 1/α = 0.333 |
| θ_n / √(log n), N(0,1) | 1.000 (exact: M=e^θ²) | 1 |
| median (n/ESS)/M_θ for M_θ ≤ n/100, Beta(2,5) | 0.9856 | 1 |
| median (n/ESS)/M_θ for M_θ ≤ n/100, Uniform(0,1) | 0.9992 | 1 |
| median (n/ESS)/M_θ for M_θ ≤ n/100, Weibull k=3 (rev.) | 0.9872 | 1 |
| median (n/ESS)/M_θ for M_θ ≤ n/100, N(0,1) | 0.869 | 1  (theory) — **not met** |
| median (n/ESS)/M_θ for M_θ ≤ n/100, N(0,I₁₀) | 0.926 | 1  (theory) — **not met** |
| median (n/ESS)/M_θ for M_θ ≤ n/100, Exp(5) | 0.251 | 1  (theory) — **not met** |
| median (n/ESS)/M_θ for M_θ ≤ n/100, Pareto(2) ⚠ out-of-scope | 0.241 | 1  (theory) — **not met** |
| KS(θ(sup−X_θ), Gamma(α,1)) at θ=1000, Beta(2,5) | 0.00237 | → 0 (MC floor ≈ 0.002) |
| KS(θ(sup−X_θ), Gamma(α,1)) at θ=1000, Uniform(0,1) | 0.0022 | → 0 (MC floor ≈ 0.002) |
| KS(θ(sup−X_θ), Gamma(α,1)) at θ=1000, Weibull k=3 (rev.) | 0.00129 | → 0 (MC floor ≈ 0.002) |
| Thm 4: (1−F(𝓜−1/θ))·M_θ / (2^−α/Γ(1+α)) at θ=10⁴, Beta(2,5) | 1.0007 | 1 |
| Thm 4: (1−F(𝓜−1/θ))·M_θ / (2^−α/Γ(1+α)) at θ=10⁴, Uniform(0,1) | 1 | 1 |
| Thm 4: (1−F(𝓜−1/θ))·M_θ / (2^−α/Γ(1+α)) at θ=10⁴, Weibull k=3 (rev.) | 1 | 1 |
| Beta(2,5), M/n=1: KS(SNIS, PPP limit) vs KS(SNIS, Gamma) | 0.057 vs 0.210 | PPP explains the distortion |
| Beta(2,5), M/n=300: KS(sample-maximizer, Weibull) | 0.0398 | mean top-1 weight 0.81 |
| max over r of abs gap, E[top-1](n) vs PPP limit, n=10³/10⁴/10⁵/10⁶, Beta(2,5) | 0.026 / 0.031 / 0.027 / 0.071 | small, no n-trend: at Monte-Carlo noise level (SE ≈ 0.3/√reps ≈ 0.015–0.06) |
| max over r of abs gap, E[top-1](n) vs PPP limit, n=10³/10⁴/10⁵/10⁶, Uniform(0,1) | 0.016 / 0.016 / 0.039 / 0.031 | small, no n-trend: at Monte-Carlo noise level (SE ≈ 0.3/√reps ≈ 0.015–0.06) |
| max over r of abs gap, E[top-1](n) vs PPP limit, n=10³/10⁴/10⁵/10⁶, Weibull k=3 (rev.) | 0.013 / 0.026 / 0.021 / 0.052 | small, no n-trend: at Monte-Carlo noise level (SE ≈ 0.3/√reps ≈ 0.015–0.06) |
<!-- END:checks_table -->

## Reference

Iyer, S. R., Mandal, H., Gupta, D., Gupta, R., Bandyopadhyay, A., Bassamboo, A., Juneja, S. K., & Gupta, V. (2026).
**Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions.**
*Proceedings of the 29th International Conference on Artificial Intelligence and Statistics (AISTATS 2026)*, PMLR Volume 300.
Paper (PDF, included in this repo): **[paper/iyer26a.pdf](paper/iyer26a.pdf)**

```bibtex
@inproceedings{iyer2026tilting,
  title     = {Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions},
  author    = {Iyer, Sarvesh Ravichandran and Mandal, Himadri and Gupta, Dhruman and Gupta, Rushil and Bandyopadhyay, Agniv and Bassamboo, Achal and Juneja, Sandeep Kumar and Gupta, Varun},
  booktitle = {Proceedings of the 29th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {300},
  year      = {2026}
}
```

This repository is an independent numerical companion by Raghav Yadav; it is not affiliated with or endorsed by the authors.

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                      # 14 unit tests (normalisation, shift invariance, systematic resampling, closed-form M, SMC smoke test, ...)
python scripts/run_all.py      # ~3 min on 4 CPU cores -> figures/, reports/summary.json, reports/tables.md
python scripts/render_readme.py  # refresh the tables in this README from summary.json
```

`configs/{bounded,unbounded,diffusion}.yaml` hold every experiment parameter and seed. `python scripts/run_all.py --only reproduce,benchmark,diffusion` reruns a subset.

## Layout

```
src/tiltlab/distributions/catalog.py   beta_2_5, uniform_0_1, weibull_k3, exp_5, gaussian_1d, pareto_2 (control), gaussian_d
src/tiltlab/tilting/empirical.py       log-sum-exp SNIS, ESS, top-1, systematic resampling
src/tiltlab/tilting/theoretical.py     exact M_θ (closed form / quadrature), θₙ solver, exact tilted reference draws
src/tiltlab/metrics/                   weighted KS, 1-D & sliced Wasserstein, ESS diagnostics
src/tiltlab/diffusion/                 toy VP diffusion, tilt weights, adaptive SMC tempering
src/tiltlab/experiments/               reproduce.py, benchmark.py, diffusion_exp.py
reports/technical_report.md            derivations, protocol, limitations
paper/iyer26a.pdf                      the paper this repo reproduces
```

## Modelling choices worth knowing

* `weibull_k3` is the *reversed* Weibull (support (−∞,0], bounded, α=3) — the Weibull-domain member; the ordinary Weibull(3) is unbounded light-tailed.
* `pareto_2` uses `g(x)=log x` because `E e^{θx}=∞` for any θ>0; tilted law is Pareto(2−θ). Out of scope by construction.
* Exp(5): `M_θ=(λ−θ)²/(λ(λ−2θ))` is *finite* for θ<λ/2 and diverges at the pole (not "exponential in θ").
* Metrics are computed against exact tilted draws (100k) so KS has a ≈0.003 noise floor; `gaussian_d` metrics use the projection on the tilt direction, Pareto uses `log x` (W₁ would be infinite otherwise).
