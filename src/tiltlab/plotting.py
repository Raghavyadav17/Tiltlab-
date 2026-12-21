"""Shared plotting style (Okabe-Ito colour-blind-safe palette)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"beta_2_5": "#0072B2", "uniform_0_1": "#E69F00", "weibull_k3": "#009E73",
          "gaussian_1d": "#D55E00", "exp_5": "#CC79A7", "gaussian_d": "#56B4E9", "pareto_2": "#555555"}
LABELS = {"beta_2_5": "Beta(2,5)  [bounded, α=5]", "uniform_0_1": "Uniform(0,1)  [bounded, α=1]",
          "weibull_k3": "Weibull k=3, reversed  [bounded, α=3]", "gaussian_1d": "N(0,1)  [unbounded]",
          "exp_5": "Exp(5)  [unbounded]", "gaussian_d": "N(0,I₁₀)  [unbounded, d=10]",
          "pareto_2": "Pareto(2)  [OUT-OF-SCOPE control]"}
N_COLORS = ["#CFE3F3", "#7FB2DC", "#2171B5", "#08306B", "#000000"]


def style():
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 170, "font.size": 10.5, "axes.titlesize": 11.5,
                         "axes.labelsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False, "legend.fontsize": 9,
                         "figure.constrained_layout.use": True})


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
