#!/usr/bin/env python
"""Run every experiment: writes figures/*.png, reports/summary.json and reports/tables.md."""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiltlab.experiments.benchmark import beyond_finite_M, run_benchmark  # noqa: E402
from tiltlab.experiments.diffusion_exp import run_diffusion  # noqa: E402
from tiltlab.experiments.reproduce import run_reproduce  # noqa: E402


def load(name):
    return yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml"))


def main():
    quick = "--only" in sys.argv
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if quick else ["reproduce", "benchmark", "diffusion"]
    b, u, d = load("bounded"), load("unbounded"), load("diffusion")
    fig = ROOT / "figures"; fig.mkdir(exist_ok=True)
    out_path = ROOT / "reports" / "summary.json"
    summary = json.loads(out_path.read_text()) if (quick and out_path.exists()) else {}
    summary["meta"] = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                       "scipy": scipy.__version__, "seeds": {"bounded": b["seed"], "unbounded": u["seed"], "diffusion": d["seed"]},
                       "device": "cpu", "dtype": "float64"}
    t0 = time.time()
    if "reproduce" in only:
        summary["reproduce"] = run_reproduce(b, u, fig); print("reproduce done", time.time() - t0, flush=True)
    if "benchmark" in only:
        summary["benchmark"] = run_benchmark(u, fig, u["seed"] + 10)
        summary["beyond_finite_M"] = beyond_finite_M(u, u["seed"] + 11); print("benchmark done", time.time() - t0, flush=True)
    if "diffusion" in only:
        summary["diffusion"] = run_diffusion(d, fig); print("diffusion done", time.time() - t0, flush=True)
    summary["meta"]["total_runtime_sec"] = time.time() - t0
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1, default=float))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
