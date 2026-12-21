# TiltLab technical report

Independent numerical companion to *Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions* (AISTATS 2026). Produced by `scripts/run_all.py`; numbers in `reports/summary.json`. Figures are in `figures/` and embedded in the README.

Reference: Iyer et al., *Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions*, AISTATS 2026, PMLR 300 (full citation in the README; PDF in `paper/iyer26a.pdf`).

## 0. Status and honesty notes

* Checked against the paper (PMLR 300): Theorem 4's constant $2^{-\alpha }/\Gamma (1+\alpha )$ is reproduced numerically (`theorem4` in `summary.json`); Theorems 5–6 are the Gamma limit and three regimes tested in Figs. 3, 5, 6. The explicit PPP intensity and Weibull scaling in §3 are my derivation (the paper states Thm 6b abstractly and normalises Thm 6c by $\mathcal{M}-F⁻¹(1-1/n)$; same law up to a constant).
* Beyond the paper: the benchmark across laws, the Exp/Pareto behaviour for $\theta \geq \theta_{M,\max}$, and the diffusion experiment (§4.4).
* **Scope caveat:** the unbounded theorem assumes light tails; heavy tails (Fréchet domain, e.g. Pareto) are an acknowledged open limitation. `pareto_2` is an **out-of-scope control** and is plotted dashed/grey everywhere.
* Only simulation evidence is offered — no proofs, finite n ≤ 10⁶, ≤ 400 replications.

## 1. Setup and implementation

* Weights $wᵢ = softmax(\theta ᵀg(Xᵢ))$ (log-sum-exp). Verified overflow-free at `logw ~ 10⁴` and $\theta ~ 10⁶$ (tests).
* $M_\theta = exp(logmgf(2\theta ) - 2 logmgf(\theta ))$: closed form for Uniform, Gaussian, Exp, Pareto(log-tilt); for Beta(2,5) and reversed Weibull(3) by trapezoid quadrature in $u = \theta (sup-x)$ (2·10⁵ nodes, truncated at u=60), cross-checked against `scipy.integrate.quad` to 1e-6 (test).
* $\theta_n$ solves $M_{\theta_{n}}=r\cdot n$ by Brent root-finding (`log M` is increasing in $\theta$).
* Reference tilted draws: closed form (Uniform, Gaussian, Exp($\lambda$−$\theta$), Pareto($\alpha$−$\theta$)) or grid inverse-CDF (Beta, Weibull).
* Metrics against the reference: weighted two-sample KS, $W_1$ (normalised by sd($P_\theta$)), top-1 weight, ESS.
* Laws: Beta(2,5) ($\alpha$=5, c=30), Uniform(0,1) ($\alpha$=1, c=1), reversed Weibull k=3 ($\alpha$=3, c=3); N(0,1); Exp(5); N(0,$I_{10}$) tilted along a unit vector; Pareto(2) with `g=log x`.

## 2. $M_\theta$ growth (Fig. 1)

For bounded laws with $f(sup-t) \approx c t^{\alpha -1}$: $E e^{\theta (X-sup)} \approx c\Gamma (\alpha )\theta^{-\alpha }$, so
$M_\theta \approx \theta^{\alpha} / (c\Gamma (\alpha )2^{\alpha} )$. Measured: relative error of this asymptote at $\theta$=300 is 2.5 % (Beta, slow $O(1/\theta )$ correction), 4·10⁻⁶ (Weibull), 0 (Uniform: exact $M=\theta /2$ asymptotically). Fitted slope of log $\theta_n$ vs log n: 0.204 / 1.000 / 0.333 vs $1/\alpha$ = 0.2 / 1 / 1/3. For N(0,1), $M=e^{\theta^2}$ so $\theta_{n}=\sqrt{log n}$ exactly.

## 3. Limit laws for bounded distributions (derivation)

Let $Tᵢ = \theta_{n}(sup - Xᵢ)$. Then $n\cdot P(T \leq t) \approx n c t^{\alpha} /(\alpha \theta_{n}^{\alpha} )$. Substituting $\theta_{n}^{\alpha} = M c \Gamma (\alpha ) 2^{\alpha}$ gives the mean measure
$μ([0,t]) = (t/2)^{\alpha} / (r \Gamma (\alpha +1))$, `r = M/n`.
The points `{Tᵢ}` converge to a Poisson random measure with this mean measure; SNIS weights are $e^{-Tᵢ}$.
* $r\to 0$: intensity ∝ $t^{\alpha -1}$ with a huge multiplier ⇒ weighted law → Gamma($\alpha$,1).
* `r` finite: random weighted measure (simulated with $T_{k} = 2(G_{k} r\Gamma (\alpha +1))^{1/\alpha }$, $G_{k}$ unit-Poisson arrivals).
* $r\to \infty$: $P(T_{min}/r^{1/\alpha } > s) = exp(-(s/2)^{\alpha} /\Gamma (\alpha +1))$ — Weibull — and top-1 weight → 1.

## 4. Results

Tables (auto-generated from `summary.json`):

### 4.1 Consistency checks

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

### 4.2 Benchmark (n=10⁴)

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

### 4.3 Beyond the finite-M range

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

### 4.4 Diffusion toy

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

## 5. Interpretation

1. **Bounded laws behave as described.** $M_\theta$ polynomial with the predicted exponent; $n/ESS\approx M_\theta$ to <2 % when $M_\theta \leq n/100$; curves for n=10³…10⁶ coincide with the simulated PPP limit within MC noise; the collapse regime follows the Weibull maximiser law (KS 0.04, 600 reps); rescaled tilted laws approach Gamma($\alpha$,1) (floor-level KS by $\theta$≈10–50 for $\alpha$=1,3; 0.0024 at $\theta$=1000 for $\alpha$=5).
2. **"Accurate" is a limit, not a threshold.** KS ≈ 0.87√($M/n$) in this range: 0.09 at $M/n$=0.01 versus an i.i.d. floor of ≈0.009.
3. **Unbounded light tails — finite-n picture is different from the bounded one (not contradicting the theorem, which is asymptotic).** For N(0,1) the one-parameter collapse in `M/n` is absent at n ≤ 10⁵ (top-1 share at fixed `M/n` falls with n) and `n/ESS` is 13 % below $M_\theta$ already at $M_\theta =n/100$. For Exp(5), $\theta_n$→$\lambda$/2 is a boundary where `M` is dominated by events of probability ≪1/n; the sample sees weights with tail index ≈2 and ESS/n ≈ 0.35 regardless of `M/n`. The real breakdown happens for $\theta$>$\lambda$/2 ($M=\infty$), where `n/ESS` grows polynomially in n (exponent ≈ $2\theta /\lambda -1$, noisy).
4. **Pareto control** behaves like Exp in these experiments. Because it is out of scope, no inference is drawn about theory coverage.
5. **Diffusion toy.** Reward tilts that make $M_\theta /n$ ≳ 0.05 cut SNIS ESS/n to ≲ 0.05 and KS grows from 0.02 to 0.38 ($\theta$=5). Adaptive SMC tempering halves the error but, with the learned score, saturates at KS ≈ 0.18; with the analytic score (ablation) it reaches 0.022, so the residual is score-model error, not the tempering scheme. SMC uses $stages\times 5$ extra score evaluations (4 stages at $\theta$=5), so equal-compute comparisons would be less favourable to SNIS than shown.

## 6. Limitations

* Finite-n simulations; unbounded-law conclusions are about n ≤ 10⁵ only.
* Same base samples are reused across the r-grid within a replication (curves are correlated; error bars not drawn; bounded-law agreement with PPP quoted only up to MC noise ≈ 0.3/√reps in top-1).
* PPP simulation truncated at $T \approx 30$ (≤2·10⁵ points); negligible for $r \geq 0.03$.
* Diffusion experiment: 2-D, single toy model, ULA moves are unadjusted; 8 reps × 2000 particles.
* Beta(2,5) converges slowly in $\theta$ ($O(1/\theta )$ corrections) — visible as the 2.5 % asymptote error at $\theta$=300.
