"""Summary, delay estimate and plots of a flight log written by best_cont.py (FLIGHT_LOG=1).

    python tools/flight_report.py                       # newest log in logs/flights
    python tools/flight_report.py logs/flights/flight_20261209_143000.npz --show
    python tools/flight_report.py logs/flights/*.npz --no-plot    # table of several flights

Printed per flight: duration, gates passed, how the flight ended (mode at the end, minimum
height, maximum tilt), loop period and solver time, observer state (thrust factor kappa,
disturbance), one-step prediction errors of the MPCC model and the delay estimate: the shift
(in control steps) at which the measured tilt best matches the tilt the MPCC predicted for the
next step. In simulation this is ~1 step (no delay); every extra step on the real drone is
latency (motion capture + radio + firmware) that the model does not contain.
A PNG with the main time series is written next to the log.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import fire
import numpy as np

MODES = {0: "take-off", 1: "MPCC", 2: "fallback", 3: "rescue", 4: "watchdog"}


def _r(x: np.ndarray, k: int = 3) -> list:
    """Rounded list of float64 values (float32 would print as 0.07999999821)."""
    return np.round(np.asarray(x, dtype=np.float64), k).tolist()


def load(path: str | Path) -> dict:
    """Load a log as a dict of arrays; 'meta' is decoded, paths are collected in 'paths'."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["paths"] = [(int(t), d.pop(f"path_{i}")) for i, t in enumerate(d["path_tick"])]
    return d


def delay_steps(d: dict, max_shift: int = 8) -> tuple[float, np.ndarray]:
    """Shift k at which measured tilt(t + k) best matches the predicted x1 tilt of step t.

    Returns the (sub-step, parabolic fit) minimum and the RMS error per shift 0..max_shift.
    """
    pred = d["x1"][:, 3:5]
    meas = d["tilt"]
    ok = (d["mode"] == 1) & np.all(np.isfinite(pred), axis=1)
    rms = np.full(max_shift + 1, np.nan)
    for k in range(max_shift + 1):
        idx = np.nonzero(ok[: len(ok) - k])[0]
        if len(idx) > 20:
            rms[k] = np.sqrt(np.mean((meas[idx + k] - pred[idx]) ** 2))
    if np.all(np.isnan(rms)):
        return np.nan, rms
    k = int(np.nanargmin(rms))
    if 0 < k < max_shift and np.all(np.isfinite(rms[k - 1 : k + 2])):
        a, b, c = rms[k - 1 : k + 2]
        den = a - 2 * b + c
        if den > 0:
            return k + 0.5 * (a - c) / den, rms
    return float(k), rms


def tilt_ratio(d: dict) -> float | None:
    """Reached / commanded horizontal acceleration g*tan(tilt) in steady MPCC phases (D28).

    Target: ~1.0. Real flights without gain gave ~0.47, the simulation 1.00. With a gain
    ``acc_h_gain`` > 1 the ratio should rise towards 1.0 (the command is the MPCC's, unscaled).
    """
    if "tilt_cmd" not in d or "dtilt" not in d:
        return None
    m = (
        (d["mode"] == 1)
        & np.all(np.isfinite(d["tilt_cmd"]), axis=1)
        & (np.degrees(np.linalg.norm(d["dtilt"], axis=1)) < 20)
        & (np.linalg.norm(d["pos"] - d["ref"], axis=1) < 0.1)
    )
    if m.sum() < 20:
        return None
    c = np.tan(d["tilt_cmd"][m]).ravel()
    y = np.tan(d["tilt"][m]).ravel()
    return round(float(np.sum(c * y) / np.sum(c * c)), 2)


def summary(d: dict) -> dict:
    """Key numbers of one flight."""
    meta = d["meta"]
    freq = meta.get("freq", 50)
    mode = d["mode"].astype(int)
    cos_tilt = np.cos(d["tilt"][:, 0]) * np.cos(d["tilt"][:, 1])
    tilt_tot = np.degrees(np.arccos(np.clip(cos_tilt, -1, 1)))
    dt = np.diff(d["t"]) * 1000.0
    mpc = mode == 1
    k_d, rms = delay_steps(d)
    # One-step prediction error of the velocity (MPCC model vs. measurement), MPCC steps only
    v_err = d["vel"][1:] - d["x1"][:-1, 5:8]
    v_ok = mpc[:-1] & mpc[1:] & np.all(np.isfinite(v_err), axis=1)
    air = mode > 0
    return {
        "tag": meta.get("tag") or None,  # FLIGHT_TAG at recording time (e.g. the estimator)
        "steps": int(len(mode)),
        "duration_s": round(float(d["t"][-1]), 2) if len(mode) else 0.0,
        # the final observation (after the last step) is in the metadata of newer logs
        "gates": f"{int(meta.get('final', {}).get('n_gates_passed', d['n_gates_passed'][-1]))}"
        f"/{len(meta.get('gate_sequence', []))}",
        "attitude_rejected": int(d["att_rejected"].sum()) if "att_rejected" in d else None,
        "end_mode": MODES.get(int(mode[-1]), "?"),
        "end_pos": _r(d["pos"][-1], 2),
        "min_z_air": round(float(d["pos"][air, 2].min()), 3) if air.any() else None,
        "max_tilt_deg": round(float(tilt_tot.max()), 1),
        "max_speed": round(float(np.linalg.norm(d["vel"], axis=1).max()), 2),
        "modes": {MODES[m]: int((mode == m).sum()) for m in MODES if (mode == m).any()},
        "loop_ms_mean_p95_max": _r([dt.mean(), np.percentile(dt, 95), dt.max()], 1)
        if len(dt)
        else None,
        "solve_ms_p95": round(float(np.nanpercentile(d["solve_ms"], 95)), 1) if mpc.any() else None,
        "comp_ms_p95": round(float(np.percentile(d["comp_ms"], 95)), 1),
        "kappa_end_min_max": _r([d["kap"][-1], d["kap"].min(), d["kap"].max()]),
        "dist_end": _r(d["dist"][-1], 2),
        "f_cmd_max": round(float(d["f_cmd"].max()), 3),
        "v_pred_err_rms": _r(np.sqrt(np.mean(v_err[v_ok] ** 2, axis=0))) if v_ok.any() else None,
        "tilt_ratio": tilt_ratio(d),
        "delay_steps": round(k_d, 2) if np.isfinite(k_d) else None,
        "delay_ms_extra": round((k_d - 1) * 1000 / freq, 0) if np.isfinite(k_d) else None,
        "tilt_rms_per_shift": _r(rms, 4),
    }


def plot(d: dict, out: Path, show: bool = False) -> None:
    """Main time series of one flight as a PNG."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = d["t"]
    fig, ax = plt.subplots(3, 2, figsize=(14, 11))
    # Top view: flown path, last reference path, gates, poles
    a = ax[0, 0]
    if d["paths"]:
        a.plot(d["paths"][0][1][:, 0], d["paths"][0][1][:, 1], ":", c="grey", label="path (start)")
        a.plot(d["paths"][-1][1][:, 0], d["paths"][-1][1][:, 1], "--", c="g", label="path (last)")
    a.plot(d["pos"][:, 0], d["pos"][:, 1], c="b", label="flown")
    g, o = d["gates_pos"][-1], d["obstacles_pos"][-1]
    a.scatter(g[:, 0], g[:, 1], marker="s", c="orange", label="gates (last obs)")
    a.scatter(o[:, 0], o[:, 1], marker="o", c="k", label="poles (last obs)")
    a.plot(*d["pos"][-1, :2], "rx", ms=12)
    a.set_aspect("equal"), a.legend(fontsize=7), a.set_title("top view")
    # Height
    a = ax[0, 1]
    a.plot(t, d["pos"][:, 2], label="z")
    a.plot(t, d["ref"][:, 2], "--", label="z ref (projection)")
    a.set_title("height [m]"), a.legend(fontsize=7)
    # Speed and limit
    a = ax[1, 0]
    a.plot(t, np.linalg.norm(d["vel"], axis=1), label="|v|")
    a.plot(t, d["v_lim"], "--", label="speed limit at s")
    a.plot(t, np.linalg.norm(d["pos"] - d["ref"], axis=1), label="distance to reference [m]")
    a.set_title("speed [m/s]"), a.legend(fontsize=7)
    # Tilt: command, prediction, measurement
    a = ax[1, 1]
    for i, name in enumerate(("roll", "pitch")):
        line = a.plot(t, np.degrees(d["tilt"][:, i]), label=f"{name} meas")[0]
        a.plot(t, np.degrees(d["tilt_cmd"][:, i]), ":", c=line.get_color(), label=f"{name} cmd")
        a.plot(
            t + t[1] - t[0] if len(t) > 1 else t,
            np.degrees(d["x1"][:, 3 + i]),
            "--",
            c=line.get_color(),
            alpha=0.6,
            label=f"{name} pred (t+1)",
        )
    a.set_title("tilt [deg]"), a.legend(fontsize=7, ncol=2)
    # Thrust and observer
    a = ax[2, 0]
    a.plot(t, d["f_cmd"], label="f_cmd [N]")
    a.plot(t, d["kap"], label="kappa (thrust factor)")
    for i, c in enumerate("xyz"):
        a.plot(t, d["dist"][:, i], label=f"dist {c} [m/s^2]")
    a.set_title("thrust / observer"), a.legend(fontsize=7)
    # Timing and mode
    a = ax[2, 1]
    if len(t) > 1:
        a.plot(t[1:], np.diff(t) * 1000, label="loop period [ms]")
    a.plot(t, d["solve_ms"], label="solve [ms]")
    a.plot(t, d["comp_ms"], label="compute_control [ms]")
    a.plot(t, d["mode"] * 5, label="mode x5 (0 take-off, 1 MPCC, 2 fallback, 3 rescue, 4 watchdog)")
    a.set_title("timing"), a.legend(fontsize=7)
    for a in ax.flat[1:]:
        a.set_xlabel("t [s]"), a.grid(alpha=0.3)
    ax[0, 0].grid(alpha=0.3)
    fig.suptitle(out.stem)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


def main(*paths: str, show: bool = False, no_plot: bool = False) -> None:
    """Report on one or several logs (default: the newest in logs/flights)."""
    files = [f for p in paths for f in sorted(glob.glob(p))] if paths else []
    if not files:
        folder = Path(__file__).resolve().parents[1] / "logs" / "flights"
        logs = sorted(folder.glob("flight_*.npz"), key=lambda p: p.stat().st_mtime)
        logs = [p for p in logs if not p.name.endswith(".tmp.npz")]
        if not logs:
            sys.exit("no logs found in logs/flights (set FLIGHT_LOG=1 before flying)")
        files = [str(logs[-1])]
    for f in files:
        d = load(f)
        print(f"== {f}")
        print(json.dumps(summary(d), indent=1))
        if not no_plot:
            png = Path(f).with_suffix(".png")
            plot(d, png, show)
            print(f"plot: {png}")


if __name__ == "__main__":
    fire.Fire(main)
