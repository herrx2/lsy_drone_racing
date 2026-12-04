"""Joint TuRBO search for the lap time under a success constraint (CLAUDE.md, D19 step 22).

Objective: minimise the mean lap time of successful runs; penalty when the lower 95 % bound of
the success rate falls below ``rate_min``. The plan-level parameters stay fixed (cached plans),
only runtime parameters of the level-3 preset are searched jointly. Uses the GP of ``turbo.py``
and the parallel evaluation of ``sweep.py``; results are appended to a JSON-lines log.

    python tools/turbo_time.py --budget 20 --log tools/turbo_runs/turbo_time.jsonl
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import fire
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep import evaluate, summary  # noqa: E402
from turbo import GP  # noqa: E402

# name: (lower, upper, value of the preset)
SPACE = {
    "topt_vf": (0.95, 1.15, 1.05),
    "ds_add": (0.05, 0.30, 0.15),
    "tilt_max": (0.80, 1.00, 0.90),
    "v_pass": (2.0, 3.0, 2.5),
    "v_max": (3.0, 4.0, 3.5),
    "k_dist": (0.10, 0.25, 0.15),
    "gate_w": (0.08, 0.11, 0.09),
    "push_pole": (0.15, 0.18, 0.165),
    "margin": (0.01, 0.03, 0.02),
}
NAMES = list(SPACE)
LO = np.array([SPACE[k][0] for k in NAMES])
HI = np.array([SPACE[k][1] for k in NAMES])
PRESET = np.array([SPACE[k][2] for k in NAMES])


def objective(s: dict, rate_min: float) -> tuple[float, float]:
    """Score to maximise (= -time - penalty) and the lower 95 % bound of the success rate."""
    p = s["ok"] / s["n"]
    lb = p - 1.96 * math.sqrt(p * (1 - p) / s["n"])
    t = s["t"] if s["t"] is not None else 30.0
    return -t - 20.0 * max(0.0, rate_min - lb), lb


def main(
    budget: int = 20,
    n_init: int = 7,
    seeds: str = "0:40,100:160,200:300",
    procs: int = 8,
    rate_min: float = 0.80,
    log: str = "tools/turbo_runs/turbo_time.jsonl",
    seed: int = 1,
) -> None:
    """Run the constrained TuRBO search (resumable via the log)."""
    log_p = Path(log)
    hist = [json.loads(x) for x in log_p.read_text().splitlines() if x.strip()] if log_p.exists() else []
    dim = len(NAMES)
    rng = np.random.default_rng(seed + len(hist))
    length, n_succ, n_fail = 0.8, 0, 0
    for h in hist:
        length, n_succ, n_fail = h["tr"]

    def run(u: np.ndarray, phase: str) -> dict:
        x = LO + np.clip(u, 0, 1) * (HI - LO)
        params = {k: round(float(v), 4) for k, v in zip(NAMES, x)}
        t0 = time.time()
        s = summary(evaluate(params, seeds, procs))
        sc, lb = objective(s, rate_min)
        row = {"i": len(hist), "phase": phase, "u": [round(float(v), 5) for v in u], "params": params,
               "score": sc, "lb": round(lb, 4), **s, "minutes": round((time.time() - t0) / 60, 1),
               "tr": [length, n_succ, n_fail]}
        hist.append(row)
        with log_p.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{row['i']:2d}] {phase} ok={s['ok']}/{s['n']} t={s['t']} lb={lb:.3f} score={sc:.3f}", flush=True)
        return row

    if not hist:
        run((PRESET - LO) / (HI - LO), "init")
    sob = qmc.Sobol(dim, scramble=True, seed=seed).random(n_init)
    while len(hist) < n_init:
        run(sob[len(hist)], "init")
    while len(hist) < budget:
        x = np.array([h["u"] for h in hist])
        y = np.array([h["score"] for h in hist])
        best = float(y.max())
        if length < 0.5**4:
            length, n_succ, n_fail = 0.8, 0, 0
        gp = GP().fit(x, y)
        center = x[int(np.argmax(y))]
        w = gp.ls / np.exp(np.mean(np.log(gp.ls)))
        lo = np.clip(center - w * length / 2, 0, 1)
        hi = np.clip(center + w * length / 2, 0, 1)
        n_cand = 1024
        pert = lo + (hi - lo) * qmc.Sobol(dim, scramble=True, seed=int(rng.integers(1e9))).random(n_cand)
        mask = rng.random((n_cand, dim)) <= min(20.0 / dim, 1.0)
        mask[np.arange(n_cand), rng.integers(0, dim, n_cand)] = True
        cand = np.where(mask, pert, center)
        row = run(cand[int(np.argmax(gp.sample(cand, rng)))], "turbo")
        if row["score"] > best + 0.01:
            n_succ, n_fail = n_succ + 1, 0
        else:
            n_succ, n_fail = 0, n_fail + 1
        if n_succ == 2:
            length, n_succ = min(2 * length, 1.6), 0
        elif n_fail == 3:
            length, n_fail = length / 2, 0
        hist[-1]["tr"] = [length, n_succ, n_fail]
        log_p.write_text("".join(json.dumps(h) + "\n" for h in hist))
    best = max(hist, key=lambda h: h["score"])
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    fire.Fire(main)
