"""TuRBO-1 tuning of the level-3 runtime parameters of best_cont.py.

Trust-region Bayesian optimisation (Eriksson et al., NeurIPS 2019): a Gaussian process with a
Matern-5/2 ARD kernel models the score, candidates are drawn inside a trust region around the
best point and the next point is chosen by Thompson sampling. The trust region grows after
successes and shrinks after failures; it restarts when it gets too small.

Only parameters that neither enter the cache key of the time-optimal plan nor the acados
solver are tuned, so every evaluation reuses the cached plans and the compiled solver.

Each evaluation runs ``tools/diag.py`` on the given seeds in parallel processes. Results are
appended to a JSON-lines log, so an interrupted run resumes where it stopped.

    python tools/turbo.py --budget 40 --seeds 0:40 --procs 8 --log turbo_log.jsonl
    python tools/turbo.py --validate turbo_log.jsonl --seeds 100:160   # best point on test seeds

Only numpy / scipy are used (no BoTorch), to keep the project dependencies unchanged.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import fire
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc

REPO = Path(__file__).resolve().parents[1]

# name: (lower, upper, default of the level-3 preset)
SPACE = {
    "tilt_max": (0.75, 1.1, 1.0),
    "topt_vf": (0.5, 0.85, 0.7),
    "ds_add": (0.0, 0.5, 0.29),
    "v_max": (2.8, 4.0, 3.5),
    "v_pass": (1.5, 3.0, 2.0),
    "pass_dist": (0.2, 0.5, 0.35),
    "push_frame": (0.18, 0.26, 0.22),
    "push_pole": (0.15, 0.20, 0.165),
    "margin": (0.0, 0.04, 0.02),
    "gate_w": (0.07, 0.11, 0.09),
    "gate_tun": (0.06, 0.14, 0.10),
    "k_dist": (0.05, 0.3, 0.15),
    "k_kap": (0.05, 0.2, 0.1),
}
NAMES = list(SPACE)
LO = np.array([SPACE[k][0] for k in NAMES])
HI = np.array([SPACE[k][1] for k in NAMES])
DEFAULT = np.array([SPACE[k][2] for k in NAMES])


def to_params(u: np.ndarray) -> dict[str, float]:
    """Unit cube -> parameter dict."""
    x = LO + np.clip(u, 0.0, 1.0) * (HI - LO)
    return {k: round(float(v), 4) for k, v in zip(NAMES, x)}


def score(results: list[dict]) -> tuple[float, int, float]:
    """Success rate first; 1 failed run in 40 is worth 1.25 s of lap time."""
    ok = [r for r in results if r["ok"]]
    rate = len(ok) / len(results)
    t = float(np.mean([r["t"] for r in ok])) if ok else 30.0
    return rate - 0.02 * (t - 8.0), len(ok), t


def evaluate(params: dict, seeds: str, procs: int) -> list[dict]:
    """Run diag.py on the seeds in parallel processes and return the per-run results."""
    a, b = map(int, seeds.split(":"))
    edges = np.linspace(a, b, procs + 1).round().astype(int)
    tmp = Path(tempfile.mkdtemp(prefix="turbo_"))
    jobs = []
    for i in range(procs):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            continue
        out = tmp / f"{i}.json"
        cmd = [
            sys.executable,
            str(REPO / "tools" / "diag.py"),
            "--config=level3.toml",
            f"--seeds={lo}:{hi}",
            f"--set={json.dumps(params)}",
            f"--out={out}",
        ]
        log = open(tmp / f"{i}.log", "w")  # noqa: SIM115
        jobs.append((subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT), out))
    results = []
    for proc, out in jobs:
        proc.wait()
        results += json.loads(out.read_text())
    return results


# ---- Gaussian process (Matern 5/2, ARD) --------------------------------------------------------
def _kernel(a: np.ndarray, b: np.ndarray, ls: np.ndarray, sf2: float) -> np.ndarray:
    d = np.sqrt(np.maximum(((a[:, None, :] - b[None, :, :]) / ls) ** 2, 0.0).sum(-1))
    s5 = np.sqrt(5.0) * d
    return sf2 * (1.0 + s5 + s5**2 / 3.0) * np.exp(-s5)


class GP:
    """Exact GP regression with hyperparameters fitted by maximum marginal likelihood."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> GP:
        """Fit the hyperparameters and precompute the Cholesky factor."""
        self.x, self.mu, self.sd = x, y.mean(), max(y.std(), 1e-6)
        z = (y - self.mu) / self.sd
        dim = x.shape[1]

        def nll(th: np.ndarray) -> float:
            ls, sf2, sn2 = np.exp(th[:dim]), np.exp(th[dim]), np.exp(th[dim + 1])
            k = _kernel(x, x, ls, sf2) + (sn2 + 1e-6) * np.eye(len(x))
            try:
                c = cho_factor(k, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            alpha = cho_solve(c, z)
            return float(0.5 * z @ alpha + np.log(np.diag(c[0])).sum())

        bounds = [(np.log(0.05), np.log(4.0))] * dim + [(np.log(0.05), np.log(20.0))]
        bounds += [(np.log(1e-4), np.log(1.0))]
        best = None
        rng = np.random.default_rng(len(x))
        for _ in range(4):
            th0 = np.r_[np.log(rng.uniform(0.2, 1.5, dim)), 0.0, np.log(0.1)]
            res = minimize(nll, th0, bounds=bounds, method="L-BFGS-B")
            if best is None or res.fun < best.fun:
                best = res
        th = best.x
        self.ls, self.sf2, self.sn2 = np.exp(th[:dim]), np.exp(th[dim]), np.exp(th[dim + 1])
        k = _kernel(x, x, self.ls, self.sf2) + (self.sn2 + 1e-6) * np.eye(len(x))
        self.c = cho_factor(k, lower=True)
        self.alpha = cho_solve(self.c, z)
        return self

    def sample(self, xs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One joint posterior sample at xs (Thompson sampling)."""
        ks = _kernel(xs, self.x, self.ls, self.sf2)
        mean = ks @ self.alpha
        v = cho_solve(self.c, ks.T)
        cov = _kernel(xs, xs, self.ls, self.sf2) - ks @ v + 1e-6 * np.eye(len(xs))
        w, q = np.linalg.eigh(cov)
        f = mean + q @ (np.sqrt(np.maximum(w, 0.0)) * rng.standard_normal(len(xs)))
        return self.mu + self.sd * f


def _load(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def main(
    budget: int = 40,
    n_init: int = 8,
    seeds: str = "0:40",
    procs: int = 8,
    log: str = "turbo_log.jsonl",
    seed: int = 0,
    validate: str = "",
    top: int = 1,
) -> None:
    """Run TuRBO-1, or with --validate evaluate the best logged point(s) and the default."""
    if validate:
        rows = sorted(_load(Path(validate)), key=lambda r: -r["score"])[:top]
        for name, params in [("default", to_params((DEFAULT - LO) / (HI - LO)))] + [
            (f"best#{i}", r["params"]) for i, r in enumerate(rows)
        ]:
            res = evaluate(params, seeds, procs)
            s, n_ok, t = score(res)
            fails = [(r["seed"], r["cause"]) for r in res if not r["ok"]]
            print(f"{name}: {n_ok}/{len(res)} t={t:.2f} score={s:.4f} fails={fails} {params}")
        return

    log_p = Path(log)
    hist = _load(log_p)
    dim = len(NAMES)
    rng = np.random.default_rng(seed + len(hist))
    # Trust-region state (TuRBO defaults; failure tolerance shortened for a small budget)
    length, l_min, l_max, l_init = 0.8, 0.5**5, 1.6, 0.8
    succ_tol, fail_tol = 3, max(4, dim // 3)
    n_succ = n_fail = 0
    for h in hist:  # replay the trust-region state of a resumed run
        length, n_succ, n_fail = h["tr"]

    def run(u: np.ndarray, phase: str) -> dict:
        params = to_params(u)
        t0 = time.time()
        res = evaluate(params, seeds, procs)
        s, n_ok, t = score(res)
        row = {
            "i": len(hist),
            "phase": phase,
            "u": [round(float(v), 5) for v in u],
            "params": params,
            "score": s,
            "ok": n_ok,
            "n": len(res),
            "t": round(t, 3),
            "fails": [(r["seed"], r["cause"]) for r in res if not r["ok"]],
            "minutes": round((time.time() - t0) / 60, 1),
            "tr": [length, n_succ, n_fail],
        }
        hist.append(row)
        with log_p.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"[{row['i']:2d}] {phase:5s} score={s:.4f} ok={n_ok}/{len(res)} t={t:.2f} "
            f"L={length:.3f} ({row['minutes']} min)",
            flush=True,
        )
        return row

    # Initial design: the current preset + scrambled Sobol points
    if not hist:
        run((DEFAULT - LO) / (HI - LO), "init")
    sob = qmc.Sobol(dim, scramble=True, seed=seed).random(n_init)
    while len(hist) < n_init:
        run(sob[len(hist)], "init")

    while len(hist) < budget:
        x = np.array([h["u"] for h in hist])
        y = np.array([h["score"] for h in hist])
        best = float(y.max())
        if length < l_min:  # restart: keep the data, reset the region
            length, n_succ, n_fail = l_init, 0, 0
        gp = GP().fit(x, y)
        center = x[int(np.argmax(y))]
        w = gp.ls / np.exp(np.mean(np.log(gp.ls)))  # trust region shaped by lengthscales
        lo = np.clip(center - w * length / 2, 0.0, 1.0)
        hi = np.clip(center + w * length / 2, 0.0, 1.0)
        n_cand = 1000
        pert = lo + (hi - lo) * qmc.Sobol(dim, scramble=True, seed=int(rng.integers(1e9))).random(
            n_cand
        )
        mask = rng.random((n_cand, dim)) <= min(20.0 / dim, 1.0)
        mask[np.arange(n_cand), rng.integers(0, dim, n_cand)] = True
        cand = np.where(mask, pert, center)
        u_next = cand[int(np.argmax(gp.sample(cand, rng)))]
        row = run(u_next, "turbo")
        if row["score"] > best + 1e-3 * abs(best):
            n_succ, n_fail = n_succ + 1, 0
        else:
            n_succ, n_fail = 0, n_fail + 1
        if n_succ == succ_tol:
            length, n_succ = min(2.0 * length, l_max), 0
        elif n_fail == fail_tol:
            length, n_fail = length / 2.0, 0
        hist[-1]["tr"] = [length, n_succ, n_fail]
        lines = [json.dumps(h) for h in hist]
        log_p.write_text("\n".join(lines) + "\n")

    best = max(hist, key=lambda h: h["score"])
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    fire.Fire(main)
