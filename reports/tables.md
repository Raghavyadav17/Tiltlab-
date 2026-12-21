### regime_table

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

### checks_table

| check | measured | expected |
|---|---|---|
| $\theta_n \propto n^{1/\alpha}$, Beta(2,5) | fitted slope 0.204 | $1/\alpha$ = 0.200 |
| $\theta_n \propto n^{1/\alpha}$, Uniform(0,1) | fitted slope 1.000 | $1/\alpha$ = 1.000 |
| $\theta_n \propto n^{1/\alpha}$, Weibull k=3 (rev.) | fitted slope 0.333 | $1/\alpha$ = 0.333 |
| $\theta_n / \sqrt{\log n}$, N(0,1) | 1.000 (exact: M=e^θ²) | 1 |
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

### diffusion_table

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

### beyond_table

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
