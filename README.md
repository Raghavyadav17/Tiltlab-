# TiltLab — when does a weighted empirical sample approximate an exponentially tilted law?

An independent, fully reproducible numerical study of the AISTATS 2026 paper
**"Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions"**
(Iyer, Mandal, Gupta, Gupta, Bandyopadhyay, Bassamboo, Juneja, Gupta; PMLR 300) — PDF: [paper/iyer26a.pdf](paper/iyer26a.pdf) · [full reference](#reference).
Everything below is produced by `python scripts/run_all.py` (≈3 min, CPU, float64, fixed seeds); all figures are committed in [`figures/`](figures) and all numbers in [`reports/summary.json`](reports/summary.json).

> **Disclaimer.** This is a student's *numerical* companion, not the authors' code and not a proof. It was checked against the paper: my $M_\theta$ asymptote reproduces **Theorem 4**'s constant $2^{-\alpha }/\Gamma (1+\alpha )$ (ratio 1.0007 / 1.0000 / 1.0000 at $\theta$=10⁴), Theorem 5 (Gamma limit) and Theorem 6 (three regimes) are tested directly, and the observed $KS \approx 0.87\cdot \sqrt{M/n}$ is consistent with Theorems 1–2. The paper states the critical limit (Thm 6b) abstractly; the **explicit Poisson-intensity $(t/2)^{\alpha} /(r\Gamma (\alpha +1))$ and my Weibull scaling in the collapse regime are my own derivation** (equivalent to the paper's normalisation up to a constant). Claims marked ❌ are cases where the experiment did **not** match the simple $n/M_\theta$ expectation at finite n.
>
> **What goes beyond the paper:** (i) a head-to-head benchmark including $N(0,I_{10})$ and a heavy-tailed control, (ii) an empirical look at Exp($\lambda$) for $\lambda /2 \leq \theta < \lambda$ ($M=\infty$), which the paper flags as needing "more careful analysis", and (iii) the diffusion-model experiment in §7 (the paper lists generative models as future work).
>
> **Scope caveat.** The paper's unbounded-case theorem assumes **light tails**; heavy-tailed (Fréchet-domain) laws such as Pareto are left open. `pareto_2` is included **only as an out-of-scope control** (grey/dashed everywhere) — nothing here should be read as a claim about it being covered by the theory.

## The setting in four lines

* Target: $P(X_\theta ∈ A) = E[e^{\theta ᵀg(X)} 1_{A}] / E[e^{\theta ᵀg(X)}]$. Estimator (SNIS): $\sum e^{\theta ᵀg(Xᵢ)} 1[Xᵢ∈A] / \sum e^{\theta ᵀg(Xᵢ)}$, implemented with log-sum-exp (never overflows, even at $\theta$ = 2·10⁶).
* Difficulty: $M_\theta = E[e^{2\theta ᵀg}] / E[e^{\theta ᵀg}]^2 = 1 + cv^2$. Rule of thumb: $ESS = 1/\sum wᵢ^2 \approx n/M_\theta$.
* Regimes in $M_{\theta_{n}}/n$: → 0 accurate · → c critical (Poisson random measure) · → ∞ collapse onto the sample maximiser (Weibull law).
* Dichotomy: bounded (Weibull regime, $f(sup-t) ~ c\cdot t^{\alpha -1}$) ⇒ $M_\theta \approx \theta^{\alpha} / (c\Gamma (\alpha )2^{\alpha} )$ polynomial; light-tailed unbounded ⇒ much faster growth ($e^{\theta^2}$ for Gaussians; pole at $\theta =\lambda /2$ for Exp($\lambda$)).

## 1 · How hard is the tilt? ($M_\theta$ growth, and the $\theta_n$ that saturates n samples)

![M growth](figures/fig01_M_growth.png)

Left: exact $M_\theta$ (quadrature, dotted = asymptote) is a power law with slope $\alpha$. Right: the tilt that exactly saturates n samples grows like $n^{1/\alpha }$ for bounded laws, only like $\sqrt{log n}$ for Gaussians, and is *capped* at $\lambda /2$ (Exp) / `1` (Pareto control).

## 2 · ESS ≈ n/$M_\theta$ — true for bounded laws, ❌ **not** for the unbounded ones

![ESS vs M](figures/fig02_ess_vs_M.png)

For the three bounded laws the empirical `n/ESS` sits on the diagonal until $M_\theta ~ n/10$, then saturates below `n`. For N(0,1) it is already ~13 % low at $M_\theta \approx n/100$, and for Exp(5) and the Pareto control `n/ESS` plateaus at ≈ 2.7 **no matter how large the exact $M_\theta$ is**: $M_\theta$ is carried by events of probability ≪ 1/n that the sample never contains. So $M_\theta$ is the right *asymptotic* yardstick for bounded laws, but at finite n it can overstate the difficulty for unbounded ones.

## 3 · Three regimes, bounded laws: curves for all n collapse onto the Poisson-random-measure limit

![bounded regimes](figures/fig03_regimes_bounded.png)

Top-1 weight share (top) and $ESS\cdot M/n$ (bottom) versus $M_{\theta_{n}}/n$, for n = 10³…10⁶ (blue shades) and the simulated Poisson-random-measure (PPP) limit (red dashed, intensity derived in the report, no fitted parameters). Finite-n curves overlay the PPP limit within Monte-Carlo noise (see table below); there is no systematic trend with n.

## 4 · What the three regimes look like for Beta(2,5) ($\alpha$ = 5)

![Beta regimes](figures/fig06_three_regimes_beta25.png)

* **accurate (`M/n=0.01`)** – weighted law of $\theta_{n}(1-x)$ ≈ Gamma(5,1) (KS 0.07, dominated by $\sqrt{M/n}$ sampling error).
* **critical (`M/n=1`)** – visibly distorted (KS to Gamma 0.21) but matched by the PPP limit (KS 0.057).
* **collapse (`M/n=300`)** – SNIS is essentially the sample maximiser (mean top-1 weight 0.81); $\theta_{n}(1-X₍_{n}₎)/(M/n)^{1/\alpha }$ follows the predicted Weibull law (KS 0.040).

### The rescaled-limit claim: $\theta (sup - X_\theta ) \to Gamma(\alpha ,1)$

![Gamma limit](figures/fig05_gamma_limit.png)

KS distance to Gamma($\alpha$,1) falls to the Monte-Carlo floor for Uniform ($\alpha$=1) and reversed-Weibull ($\alpha$=3) by $\theta$≈10–50, and to 0.0024 for Beta(2,5) at $\theta$=1000 (slower, ~1/$\theta$).

## 5 · Unbounded light tails and the out-of-scope control

![unbounded regimes](figures/fig04_regimes_unbounded.png)

Here the clean "one-parameter `M/n`" collapse **does not hold** at the n tested: for N(0,1) the top-1 share at fixed `M/n` *decreases* with n, and for Exp(5) / Pareto(2) the finite-n estimator is essentially insensitive to `M/n` ($\theta_n$ is pinned to the pole). What does degrade Exp(5) is tilting **past** $\lambda /2$, where $M_\theta =\infty$:

<!-- BEGIN:beyond_table -->
| law | $\theta$ | $M_\theta$ | median n/ESS at n=10³ → 10⁴ → 10⁵ | fitted growth exponent | heuristic max(0, 2$\theta$/$\theta_{\max}$ − 1) |
|---|---|---|---|---|---|
| Exp(5) | 0.5·$\theta_{M,\max}$ = 1.25 | finite | 1.11 → 1.12 → 1.12 | 0.0025 | 0 |
| Exp(5) | 1·$\theta_{M,\max}$ = 2.5 | **∞** | 2.18 → 2.97 → 3.16 | 0.081 | 0 |
| Exp(5) | 1.25·$\theta_{M,\max}$ = 3.12 | **∞** | 4.08 → 6.92 → 14.5 | 0.27 | 0.25 |
| Exp(5) | 1.5·$\theta_{M,\max}$ = 3.75 | **∞** | 12.7 → 33.1 → 84.9 | 0.41 | 0.5 |
| Exp(5) | 1.75·$\theta_{M,\max}$ = 4.38 | **∞** | 19.1 → 86.5 → 656 | 0.77 | 0.75 |
| Pareto(2) ⚠ out-of-scope | 0.5·$\theta_{M,\max}$ = 0.5 | finite | 1.12 → 1.13 → 1.12 | 0.0017 | 0 |
| Pareto(2) ⚠ out-of-scope | 1·$\theta_{M,\max}$ = 1 | **∞** | 2.17 → 2.71 → 3.86 | 0.13 | 0 |
| Pareto(2) ⚠ out-of-scope | 1.25·$\theta_{M,\max}$ = 1.25 | **∞** | 4.6 → 7.4 → 14 | 0.24 | 0.25 |
| Pareto(2) ⚠ out-of-scope | 1.5·$\theta_{M,\max}$ = 1.5 | **∞** | 13 → 30.2 → 91.1 | 0.42 | 0.5 |
| Pareto(2) ⚠ out-of-scope | 1.75·$\theta_{M,\max}$ = 1.75 | **∞** | 27.9 → 104 → 323 | 0.53 | 0.75 |
<!-- END:beyond_table -->

(`n/ESS` grows roughly like $n^{max(0, 2\theta /\theta_{max} - 1)}$ — a tail-index heuristic, not a theorem; exponents are noisy fits over 3 values of n.) Pareto behaves identically to Exp in this experiment, which is **not** evidence the theory covers it.

## 6 · Head-to-head benchmark (n = 10⁴, 30 reps)

![benchmark](figures/fig07_benchmark.png)

<!-- BEGIN:regime_table -->
| law | $M/n$ (regime) | $\theta_n$ | $M_\theta$ | ESS/n | top-1 weight | KS(SNIS, $P_\theta$) | KS i.i.d. oracle | $W_1$ / sd($P_\theta$) |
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
| N(0,$I_{10}$) | 0.01 (accurate) | 2.15 | 100 | 0.0206 | 0.0596 | 0.0974 | 0.00926 | 0.16 |
| N(0,$I_{10}$) | 1 (critical) | 3.03 | 1e+04 | 0.00383 | 0.2 | 0.296 | 0.009 | 0.413 |
| N(0,$I_{10}$) | 100 (collapse) | 3.72 | 1e+06 | 0.00168 | 0.314 | 0.497 | 0.00869 | 0.641 |
| Pareto(2) ⚠ out-of-scope | 0.01 (accurate) | 0.997 | 100 | 0.33 | 0.00901 | 0.0182 | 0.0089 | 0.0509 |
| Pareto(2) ⚠ out-of-scope | 1 (critical) | 1 | 1e+04 | 0.327 | 0.00911 | 0.0186 | 0.00956 | 0.0514 |
| Pareto(2) ⚠ out-of-scope | 100 (collapse) | 1 | 1e+06 | 0.327 | 0.00911 | 0.0184 | 0.00908 | 0.0518 |
<!-- END:regime_table -->

Reading the table: even in the "accurate" row KS is ≈ $0.87\cdot \sqrt{M/n}$ ≈ 0.09, i.e. 10× the i.i.d. oracle floor — "accurate" means *error → 0 as $M/n \to 0$*, not "negligible at 0.01". For Exp and Pareto the rows labelled critical/collapse are **not** real regimes at this n (see §2, §5). $N(0,I_{10})$ is a sanity check that the weights see only $\theta ᵀx$, so behaviour is dimension-free and identical to the 1-D Gaussian.

## 7 · Does it matter for diffusion models? SNIS vs adaptive SMC tempering

A 2-D bimodal toy (Gaussian mixture, weights 0.7/0.3, VP-SDE, small ε-prediction MLP trained by denoising score matching, 300 reverse Euler–Maruyama steps) is reward-tilted by $e^{\theta x_{1}}$ toward the *minority* mode; the exact tilted law is a Gaussian mixture, so ground truth is exact.

![scatter](figures/fig08_diffusion_scatter.png)
![snis vs smc](figures/fig09_diffusion_snis_vs_smc.png)

<!-- BEGIN:diffusion_table -->
| $\theta$ | $M_\theta$/n | SNIS ESS/n | KS SNIS | KS SMC | sliced-$W_1$ SNIS | sliced-$W_1$ SMC | SMC stages |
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

Ablation at $\theta$=5 (KS along x₁, mean of reps): learned score, 5 moves (default): **0.179**; learned score, 20 moves: **0.193**; analytic score, 20 moves: **0.022**
<!-- END:diffusion_table -->

SMC tempering (resample + 5 Langevin moves per stage, ESS-adaptive ladder) roughly halves the KS error at $\theta$ ≥ 3, **but costs 5×(stages) extra score evaluations and is not exact**: at $\theta$=5 it still has KS ≈ 0.18 vs 0.022 with the *analytic* score, so the residual error is the learned score's error in the tilted tail (more Langevin moves did not help). The $\theta$=0 row is the diffusion-model + Langevin error floor. This is a toy; no claim about real diffusion models.

## All checks in one table

<!-- BEGIN:checks_table -->
| check | measured | expected |
|---|---|---|
| $\theta_n \propto n^{1/\alpha}$, Beta(2,5) | fitted slope 0.204 | $1/\alpha$ = 0.200 |
| $\theta_n \propto n^{1/\alpha}$, Uniform(0,1) | fitted slope 1.000 | $1/\alpha$ = 1.000 |
| $\theta_n \propto n^{1/\alpha}$, Weibull k=3 (rev.) | fitted slope 0.333 | $1/\alpha$ = 0.333 |
| $\theta_n / \sqrt{\log n}$, N(0,1) | 1.000 (exact: M=e^$\theta$²) | 1 |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, Beta(2,5) | 0.9856 | 1 |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, Uniform(0,1) | 0.9992 | 1 |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, Weibull k=3 (rev.) | 0.9872 | 1 |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, N(0,1) | 0.869 | 1  (theory) — **not met** |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, N(0,$I_{10}$) | 0.926 | 1  (theory) — **not met** |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, Exp(5) | 0.251 | 1  (theory) — **not met** |
| median (n/ESS)/$M_\theta$ for $M_\theta$ ≤ n/100, Pareto(2) ⚠ out-of-scope | 0.241 | 1  (theory) — **not met** |
| KS($\theta$(sup−$X_\theta$), Gamma($\alpha$,1)) at $\theta$=1000, Beta(2,5) | 0.00237 | → 0 (MC floor ≈ 0.002) |
| KS($\theta$(sup−$X_\theta$), Gamma($\alpha$,1)) at $\theta$=1000, Uniform(0,1) | 0.0022 | → 0 (MC floor ≈ 0.002) |
| KS($\theta$(sup−$X_\theta$), Gamma($\alpha$,1)) at $\theta$=1000, Weibull k=3 (rev.) | 0.00129 | → 0 (MC floor ≈ 0.002) |
| Thm 4: (1−F(𝓜−1/$\theta$))·$M_\theta$ / (2^−$\alpha$/Γ(1+$\alpha$)) at $\theta$=10⁴, Beta(2,5) | 1.0007 | 1 |
| Thm 4: (1−F(𝓜−1/$\theta$))·$M_\theta$ / (2^−$\alpha$/Γ(1+$\alpha$)) at $\theta$=10⁴, Uniform(0,1) | 1 | 1 |
| Thm 4: (1−F(𝓜−1/$\theta$))·$M_\theta$ / (2^−$\alpha$/Γ(1+$\alpha$)) at $\theta$=10⁴, Weibull k=3 (rev.) | 1 | 1 |
| Beta(2,5), $M/n$=1: KS(SNIS, PPP limit) vs KS(SNIS, Gamma) | 0.057 vs 0.210 | PPP explains the distortion |
| Beta(2,5), $M/n$=300: KS(sample-maximizer, Weibull) | 0.0398 | mean top-1 weight 0.81 |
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

* `weibull_k3` is the *reversed* Weibull (support (−∞,0], bounded, $\alpha$=3) — the Weibull-domain member; the ordinary Weibull(3) is unbounded light-tailed.
* `pareto_2` uses `g(x)=log x` because $E e^{\theta x}=\infty$ for any $\theta$>0; tilted law is Pareto(2−$\theta$). Out of scope by construction.
* Exp(5): $M_\theta =(\lambda -\theta )^2/(\lambda (\lambda -2\theta ))$ is *finite* for $\theta$<$\lambda$/2 and diverges at the pole (not "exponential in $\theta$").
* Metrics are computed against exact tilted draws (100k) so KS has a ≈0.003 noise floor; `gaussian_d` metrics use the projection on the tilt direction, Pareto uses `log x` ($W_1$ would be infinite otherwise).
