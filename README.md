# TiltLab

Scratch reproduction and finite-sample checks for Iyer et al. (2026), *Fundamental Limits for Weighted Empirical Approximations of Exponentially Tilted Distributions* (AISTATS 2026, PMLR 300) — [PDF](paper/iyer26a.pdf)[cite: 2].

## What I checked
- **Bounded laws** (`Beta(2,5)`, `Uniform(0,1)`, reversed `Weibull(k=3)`): $\theta_n$ slopes match $1/\alpha$, Theorem 4's constant matches, and top-1 weight / `ESS * M_θ / n` collapse across $n \in [10^3, 10^6]$ against the Poisson-random-measure curve. Rescaled errors converge to $\text{Gamma}(\alpha, 1)$.
- **Unbounded light tails** (`N(0,1)`, `N(0, I_10)`, `Exp(5)`): `ESS ≈ n / M_θ` is already off at finite $n$ for Gaussians (~13% low around $M_\theta \approx n/100$), and for `Exp(5)` the solver hits the $\lambda/2$ pole so ESS mostly degrades once you tilt past it.
- **Out-of-scope control**: `Pareto(2)` with $g(x) = \log x$ is only there to see what breaks outside the paper's assumptions.
- **Toy 2D diffusion + SMC** (`src/tiltlab/diffusion/`): VP-SDE MLP tilted toward the minority mode. At $\theta = 5$, SMC tempering with learned scores still stalls around `KS ≈ 0.18–0.19` (20 Langevin moves didn't help) vs `0.022` with the analytic score, pointing to tail score error.

## Open checks / caveats
- Relabeling the `Exp(5)` and `Pareto(2)` rows in `reports/tables.md` so they aren't misread as `critical`/`collapse` regimes.
- Double-checking the `KS i.i.d. oracle` column definition in `src/tiltlab/metrics/` and matching score-eval budgets in the diffusion comparison.
- Derivations for the PPP/Weibull scaling are in `reports/technical_report.md`.

## Run
```bash
pip install -e ".[dev]"
pytest -q
python scripts/run_all.py
python scripts/run_all.py --only reproduce,benchmark,diffusion