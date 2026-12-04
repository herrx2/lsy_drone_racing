"""Evaluate a list of parameter overrides of best_cont.py on several seed ranges.

Used for the lap-time tuning of the level-3 preset (CLAUDE.md, D19): each candidate is a dict of
``--set`` overrides for ``tools/diag.py``. All seeds are split into ``procs`` shards that run in
parallel; one JSON line per candidate is appended to the log.

    python tools/sweep.py --cands '[{}, {"topt_vf": 1.0}]' --seeds 0:40,100:160 --log speed.jsonl
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import fire
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def shards(seeds: str, procs: int) -> list[tuple[int, int]]:
    """Split comma-separated seed ranges 'a:b,c:d' into about ``procs`` contiguous shards."""
    ranges = [tuple(map(int, r.split(":"))) for r in seeds.split(",")]
    total = sum(b - a for a, b in ranges)
    out = []
    for a, b in ranges:
        k = max(1, round(procs * (b - a) / total))
        edges = np.linspace(a, b, k + 1).round().astype(int)
        out += [(int(lo), int(hi)) for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo]
    return out


def evaluate(params: dict, seeds: str, procs: int, config: str = "level3.toml") -> list[dict]:
    """Run diag.py with the overrides on all seeds and return the per-run results."""
    tmp = Path(tempfile.mkdtemp(prefix="sweep_"))
    # Warm-up: one seed alone, so that a new acados solver is compiled once and not by all
    # parallel processes into the same folder at the same time
    first = int(seeds.split(",")[0].split(":")[0])
    warm = [sys.executable, str(REPO / "tools" / "diag.py"), f"--config={config}",
            f"--seeds={first}:{first + 1}", f"--set={json.dumps(params)}"]
    subprocess.run(warm, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    jobs = []
    for i, (lo, hi) in enumerate(shards(seeds, procs)):
        out = tmp / f"{i}.json"
        cmd = [
            sys.executable,
            str(REPO / "tools" / "diag.py"),
            f"--config={config}",
            f"--seeds={lo}:{hi}",
            f"--set={json.dumps(params)}",
            f"--out={out}",
        ]
        log = open(tmp / f"{i}.log", "w")  # noqa: SIM115
        jobs.append((subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT), out))
    res = []
    for proc, out in jobs:
        proc.wait()
        res += json.loads(out.read_text())
    return res


def summary(res: list[dict]) -> dict:
    """Success rate, mean / median lap time of successful runs and the failures."""
    ok = [r for r in res if r["ok"]]
    t = [r["t"] for r in ok]
    return {
        "ok": len(ok),
        "n": len(res),
        "t": round(float(np.mean(t)), 3) if t else None,
        "t_med": round(float(np.median(t)), 3) if t else None,
        "fails": sorted((r["seed"], r["cause"]) for r in res if not r["ok"]),
        "plan_s": round(float(np.mean([r.get("plan_s", 0.0) for r in res])), 1),
    }


def main(
    cands: str | list,
    seeds: str = "0:40,100:160",
    procs: int = 8,
    log: str = "tools/turbo_runs/speed_log.jsonl",
    tag: str = "",
    config: str = "level3.toml",
) -> None:
    """Evaluate each candidate and append one JSON line per candidate to the log."""
    cands = json.loads(cands) if isinstance(cands, str) else list(cands)
    for params in cands:
        t0 = time.time()
        row = {"tag": tag, "params": params, "seeds": seeds, **summary(evaluate(params, seeds, procs, config))}
        row["minutes"] = round((time.time() - t0) / 60, 1)
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{tag} {json.dumps(params)}: {row['ok']}/{row['n']} t={row['t']} "
              f"med={row['t_med']} ({row['minutes']} min) fails={row['fails']}", flush=True)


if __name__ == "__main__":
    fire.Fire(main)
