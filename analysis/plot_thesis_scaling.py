#!/usr/bin/env python3
"""Thesis Figure 4.2: µs per agent-step vs network size and vs runs per generation
(plan_evotorch.md, Step 37b).

Two panels side by side, four versions each (analysis/thesis_style.py):
  (a) µs per agent-step vs network size n (the `neurons` sweep);
  (b) µs per agent-step vs runs per generation = P x R (the `runs` sweep, P fixed).
Median over generations 1+, compile warm-ups subtracted, IQR as error bars; hollow
markers: runs queued (not all fit on the device at once).

Inputs are plot_scaling's points.csv files, one machine each: the RTX 3070 file holds
the Optimized CPU code, the Tensor code (CPU) and the RTX 3070; the A100 file the A100.
A point flagged disturbed is refused unless --include-disturbed is given; then it is
drawn like the others and named in the caption.

Usage
-----
    python -m analysis.plot_thesis_scaling \\
        --consumer analysis/out/scaling_3070/points.csv \\
        --hpc analysis/out/scaling_a100/points.csv \\
        [--include-disturbed] --out analysis/out/<new folder>
"""

import argparse
import csv
import sys
from pathlib import Path

import analysis.thesis_style as TS

# The runs sweep's fixed population size (configs/sweeps/scaling_runs_*.yaml).
RUNS_SWEEP_P = 100
BASE = "n = 11, P = 100, R = 100"
DIMENSIONS = ("neurons", "runs")
NEED = ("machine", "dimension", "backend", "x", "disturbed", "us_per_tick_median", "us_q1", "us_q3",
        "runs_queued", "reports")


class ThesisScalingError(ValueError):
    pass


def _bool(v, what):
    if v not in ("True", "False"):
        raise ThesisScalingError(f"{what}: expected True/False, got {v!r}")
    return v == "True"


def load(path, expect, include_disturbed):
    """points.csv -> {version: {dimension: [points sorted by x]}}, plus the machine string and
    the disturbed points kept. `expect` is the set of versions this file must hold."""
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise ThesisScalingError(f"{path}: empty")
    missing = [c for c in NEED if c not in rows[0]]
    if missing:
        raise ThesisScalingError(f"{path}: missing column(s) {missing}")
    machines = {r["machine"] for r in rows}
    if len(machines) != 1:
        raise ThesisScalingError(f"{path}: more than one machine: {sorted(machines)}")
    machine = machines.pop()
    out, disturbed = {}, []
    for r in rows:
        if r["dimension"] not in DIMENSIONS:
            continue
        v = TS.version_of(r["backend"], machine)
        if v not in expect:
            raise ThesisScalingError(f"{path}: a {TS.VERSIONS[v][0]} point; this input should hold "
                                     f"{sorted(TS.VERSIONS[e][0] for e in expect)}")
        where = f"{path}: {r['dimension']} {r['backend']} x = {r['x']}"
        if _bool(r["disturbed"], where):
            if not include_disturbed:
                raise ThesisScalingError(f"{where} is flagged disturbed; check it, then pass "
                                         f"--include-disturbed to draw it (it is named in the caption)")
            disturbed.append((v, r["dimension"], int(r["x"])))
        out.setdefault(v, {}).setdefault(r["dimension"], []).append(dict(
            x=int(r["x"]), med=float(r["us_per_tick_median"]), q1=float(r["us_q1"]), q3=float(r["us_q3"]),
            queued=_bool(r["runs_queued"], where)))
    for v in expect:
        for d in DIMENSIONS:
            if not out.get(v, {}).get(d):
                raise ThesisScalingError(f"{path}: no {d} points for {TS.VERSIONS[v][0]}")
    for v in out.values():
        for d in v:
            v[d].sort(key=lambda p: p["x"])
    return machine, out, disturbed


def x_of(dimension, x):
    """Panel (a): the network size itself; panel (b): runs per generation = P x R."""
    return x if dimension == "neurons" else RUNS_SWEEP_P * x


def caption(machines, disturbed, data):
    queued = any(p["queued"] for v in data.values() for d in v.values() for p in d)
    runs = sorted({x_of("runs", p["x"]) for v in data.values() for p in v["runs"]})
    text = (f"Time per agent-step (µs, log scale) of the four code versions: (a) against the network size n, "
            f"(b) against the runs per generation (P × R with P = {RUNS_SWEEP_P}; "
            f"{TS.plain(runs[0])} to {TS.plain(runs[-1])}). Base config {BASE}, apart from the varied quantity. "
            f"Median over generations 1 and later, compile warm-ups subtracted; error bars: interquartile range. "
            + ("Hollow markers: not all runs fit on the GPU at once, the rest were queued. " if queued else "")
            + "Machines: " + "; ".join(f"{TS.threads(m)}" for m in machines) + ".")
    if disturbed:
        by = {}
        for v, d, x in disturbed:
            by.setdefault((v, d), []).append(x)
        parts = []
        for (v, d), xs in by.items():
            xs = sorted(xs)
            key = "n" if d == "neurons" else "R"
            part = f"{TS.VERSIONS[v][0]}, {key} = {' and '.join(f'{x:,}' for x in xs)}"
            if d == "runs":
                part += f", i.e. {' and '.join(TS.plain(x_of(d, x)) for x in xs)} runs per generation"
            parts.append(part)
        n = len(disturbed)
        words = {1: "One point was", 2: "Two points were", 3: "Three points were"}
        text += (f" {words.get(n, f'{n} points were')} flagged by the idle check before the "
                 f"run ({'; '.join(parts)}): a false alarm caused by the job's own previous configuration; "
                 f"{'it is' if n == 1 else 'they are'} included.")
    return text


def draw(data, out, caption_text):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), facecolor="white")
    order = [k for k in TS.VERSIONS if k in data]
    for ax, dim, panel, xlabel in ((axes[0], "neurons", "a", "network size n (neurons, log)"),
                                   (axes[1], "runs", "b", "runs per generation (log)")):
        allx, ally = [], []
        for v in order:
            pts = data[v][dim]
            xs = [x_of(dim, p["x"]) for p in pts]
            meds = [p["med"] for p in pts]
            st = TS.series_style(v)
            ax.plot(xs, meds, color=st["color"], linewidth=TS.LINE_W, zorder=2)
            ax.errorbar(xs, meds, yerr=[[p["med"] - p["q1"] for p in pts], [p["q3"] - p["med"] for p in pts]],
                        fmt="none", ecolor=st["color"], elinewidth=1.2, capsize=3, zorder=2)
            for x, p in zip(xs, pts):
                ax.plot([x], [p["med"]], linestyle="none", zorder=3,
                        **{k: w for k, w in TS.series_style(v, hollow=p["queued"]).items() if k != "linewidth"})
            allx += xs
            ally += [p["q1"] for p in pts] + [p["q3"] for p in pts]
        TS.thesis_axes(ax, xlabel, "µs per agent-step (log)", panel)
        if dim == "neurons":
            TS.plain_log(ax, "x", min(allx) * 0.93, max(allx) * 1.07, ticks=sorted(set(allx)))
        else:
            TS.plain_log(ax, "x", min(allx) * 0.7, max(allx) * 1.4)
        TS.plain_log(ax, "y", min(ally) * 0.75, max(ally) * 1.35)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], label=TS.VERSIONS[v][0], **TS.series_style(v)) for v in order]
    axes[0].legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout(w_pad=3)
    files = TS.save(fig, out, "fig_4_2_scaling", caption_text)
    plt.close(fig)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--consumer", required=True, help="points.csv of the RTX 3070 machine (3 versions)")
    ap.add_argument("--hpc", required=True, help="points.csv of the A100 machine")
    ap.add_argument("--include-disturbed", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise ThesisScalingError(f"{out} exists and is not empty; choose a new folder")
    m1, d1, x1 = load(a.consumer, {"optimized_cpu", "tensor_cpu", "gpu_consumer"}, a.include_disturbed)
    m2, d2, x2 = load(a.hpc, {"gpu_hpc"}, a.include_disturbed)
    data = {**d1, **d2}
    text = caption([m1, m2], x1 + x2, data)
    files = draw(data, out, text)
    with open(out / "fig_4_2_scaling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "dimension", "x", "x_plotted", "us_per_agent_step_median", "q1", "q3", "queued"])
        for v in [k for k in TS.VERSIONS if k in data]:
            for d in DIMENSIONS:
                for p in data[v][d]:
                    w.writerow([TS.VERSIONS[v][0], d, p["x"], x_of(d, p["x"]), p["med"], p["q1"], p["q3"], p["queued"]])
    print(text)
    print("written: " + ", ".join(str(f) for f in files) + f", {out / 'fig_4_2_scaling.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ThesisScalingError, TS.ThesisStyleError) as e:
        sys.exit(f"ERROR: {e}")
