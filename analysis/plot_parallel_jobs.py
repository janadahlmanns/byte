#!/usr/bin/env python3
"""Parallel (job array, one config per GPU) vs sequential (one job, all configs on one
GPU) on a Slurm cluster: a timeline from submission to the last result.

Inputs:
  - a sacct export (`sacct -j <array>,<seq> --format=JobID,Submit,Start,End,Elapsed,NodeList -P`);
    the array's tasks are `<array id>_<k>`, the sequential job a plain id (--sequential)
  - optional: the sequential job's run_selected report, to split its bar into its configs
    (wall_s per config from summary.csv, in run order); the rest of the job's elapsed time
    (container start, setup) is drawn before the first config
  - optional: the array tasks' reports, for the config names (summary.csv)

  (a) timeline: t = 0 is the first array task's start (parallel) and the job's own start
      (sequential); queue waiting before that is left out. Later array tasks keep their
      real offset (no GPU was free yet). End of each mode marked.
  (b) first start to last end, and GPU time used (sum of run times), per mode

Output: parallel_jobs.png / .pdf, parallel_jobs.csv.

Usage
-----
    python -m analysis.plot_parallel_jobs data/runtime_reports/large_replicates_sacct.txt \\
        --array 1881975 --sequential 1881977 \\
        --sequential-report data/runtime_reports/<..._job1881977> \\
        --array-reports data/runtime_reports/*_job1881975_* --out analysis/out/parallel_replicates
"""

import argparse
import csv
import datetime as dt
import re
import sys
from pathlib import Path

from analysis.plot_neuron_scaling import INK, INK2, SERIES, SURFACE, _style


def seconds(elapsed):
    days, _, hms = elapsed.rpartition("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + s


def load_sacct(path, array_id, seq_id):
    rows = list(csv.DictReader(open(path, newline=""), delimiter="|"))
    need = {"JobID", "Submit", "Start", "End", "Elapsed", "NodeList"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"ERROR: {path}: needs the columns {sorted(need)} (sacct ... -P)")
    T = dt.datetime.fromisoformat
    tasks = {}
    seq = None
    for r in rows:
        jid = r["JobID"]
        m = re.fullmatch(rf"{array_id}_(\d+)", jid)
        rec = dict(id=jid, submit=T(r["Submit"]), start=T(r["Start"]), end=T(r["End"]),
                   elapsed=seconds(r["Elapsed"]), node=r["NodeList"])
        if m:
            tasks[int(m.group(1))] = rec
        elif jid == str(seq_id):
            seq = rec
    if not tasks:
        raise SystemExit(f"ERROR: {path}: no task of array {array_id}")
    if seq is None:
        raise SystemExit(f"ERROR: {path}: no job {seq_id}")
    return tasks, seq


def config_walls(report):
    rows = list(csv.DictReader(open(Path(report) / "summary.csv", newline="")))
    if not rows or any(r["status"] != "ok" for r in rows):
        raise SystemExit(f"ERROR: {report}: needs configs with status ok")
    return [(r["config"], float(r["wall_s"])) for r in rows]


def short(name):
    m = re.search(r"\[(.*)\]", name)
    return m.group(1).replace("simulation_seed=", "seed ") if m else name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sacct")
    ap.add_argument("--array", required=True, help="the job array's id")
    ap.add_argument("--sequential", required=True, help="the sequential job's id")
    ap.add_argument("--sequential-report", help="its run_selected report (splits its bar into configs)")
    ap.add_argument("--array-reports", nargs="*", default=[], help="the array tasks' reports (config names)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"ERROR: {out} exists and is not empty; pick a new folder")
    tasks, seq = load_sacct(a.sacct, a.array, a.sequential)
    names = {}
    for rep in a.array_reports:
        m = re.search(rf"_job{a.array}_(\d+)$", Path(rep).name)
        if not m:
            raise SystemExit(f"ERROR: {rep}: not a report of array {a.array}")
        names[int(m.group(1))] = short(config_walls(rep)[0][0])
    segs = config_walls(a.sequential_report) if a.sequential_report else None
    if segs and sum(w for _, w in segs) > seq["elapsed"] + 5:
        raise SystemExit("ERROR: the sequential report's configs took longer than the job's elapsed time")

    # t = 0: the first array task's start (parallel), the job's own start (sequential); queue
    # waiting before those is left out (user, 2026-11-20). Later array tasks keep their real
    # offset: they started when a GPU became free.
    p0 = min(t["start"] for t in tasks.values())
    pm = lambda t: (t - p0).total_seconds() / 60            # noqa: E731
    a_end = max(t["end"] for t in tasks.values())
    par = dict(run=pm(a_end), gpu=sum(t["elapsed"] for t in tasks.values()) / 60,
               longest=max(t["elapsed"] for t in tasks.values()) / 60)
    sq = dict(run=seq["elapsed"] / 60, gpu=seq["elapsed"] / 60)
    ideal = sq["run"] / par["longest"]
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [2.3, 1]})
    order = sorted(tasks)
    ylab = []
    for i, k in enumerate(order):
        t = tasks[k]
        if pm(t["start"]) > 0:                  # started later: waited for a free GPU after the first task began
            ax.barh(i, pm(t["start"]), 0.6, left=0, color=SURFACE, edgecolor=INK2, hatch="////", linewidth=0.8)
        ax.barh(i, t["elapsed"] / 60, 0.6, left=pm(t["start"]), color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        ax.text(pm(t["start"]) + t["elapsed"] / 120, i, f"{t['elapsed'] / 60:.1f} min", ha="center", va="center",
                fontsize=7.5, color=SURFACE)
        if pm(t["start"]) > 0.5:
            ax.text(pm(t["end"]) + 0.8, i, f"started +{pm(t['start']):.1f} min", ha="left", va="center", fontsize=6.5,
                    color=INK2)
        ylab.append(f"task {k}: {names.get(k, '')}\n({t['node']})".replace(": \n", "\n"))
    y = len(order) + 0.4
    x = 0.0
    if segs:
        setup = seq["elapsed"] - sum(w for _, w in segs)
        ax.barh(y, setup / 60, 0.6, left=x, color=INK2, edgecolor=SURFACE, linewidth=1)
        x += setup / 60
        for name, w in segs:
            ax.barh(y, w / 60, 0.6, left=x, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5)
            ax.text(x + w / 120, y, f"{short(name)}\n{w / 60:.1f} min", ha="center", va="center", fontsize=7,
                    color=SURFACE)
            x += w / 60
    else:
        ax.barh(y, sq["run"], 0.6, left=x, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5)
    ylab.append(f"sequential: all {len(segs) if segs else ''} configs\n({seq['node']})".replace("all  configs", "all configs"))
    ax.axvline(par["run"], color=SERIES[0], linewidth=1, linestyle="--")
    ax.text(par["run"], -0.75, f" array done: {par['run']:.1f} min", color=INK, fontsize=8, va="center")
    ax.axvline(sq["run"], color=SERIES[1], linewidth=1, linestyle="--")
    ax.text(sq["run"], -0.75, f"sequential done: {sq['run']:.1f} min ", color=INK, fontsize=8, va="center", ha="right")
    ax.set_yticks(list(range(len(order))) + [y])
    ax.set_yticklabels(ylab, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_ylim(y + 0.6, -1.2)
    ax.set_xlim(0, sq["run"] * 1.03)
    ax.legend(handles=[Patch(facecolor=SURFACE, edgecolor=INK2, hatch="////", label="waiting for a free GPU"),
                       Patch(color=SERIES[0], label="one config per GPU (job array)"),
                       Patch(color=SERIES[1], label="configs one after another (one job)")]
              + ([Patch(color=INK2, label="job setup")] if segs else []),
              fontsize=7.5, frameon=False, labelcolor=INK, loc="center right", bbox_to_anchor=(1.0, 0.6))
    _style(ax, "(a) Running time", "minutes since the first simulation started (array) / since the job started "
           "(sequential)", "")

    labels = ["first start to last end", "GPU time\n(sum of run times)"]
    vals = [(par["run"], sq["run"]), (par["gpu"], sq["gpu"])]
    w = 0.36
    for j, (pv, sv) in enumerate(vals):
        bx.bar(j - w / 2 - 0.02, pv, w, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        bx.bar(j + w / 2 + 0.02, sv, w, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5)
        bx.text(j - w / 2 - 0.02, pv, f"{pv:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        bx.text(j + w / 2 + 0.02, sv, f"{sv:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        bx.text(j, max(pv, sv) * 1.1, f"{sv / pv:.2f}× faster" if j == 0 else f"{(pv / sv - 1) * 100:+.0f}%",
                ha="center", fontsize=8.5, color=INK, fontweight="bold")
    bx.set_xticks(range(len(vals)))
    bx.set_xticklabels(labels, fontsize=7.5)
    bx.set_ylim(0, max(max(v) for v in vals) * 1.3)
    bx.legend(handles=[Patch(color=SERIES[0], label=f"job array ({len(tasks)} GPUs)"),
                       Patch(color=SERIES[1], label="sequential (1 GPU)")],
              fontsize=7.5, frameon=False, labelcolor=INK, loc="upper left")
    _style(bx, "(b) Minutes per mode", "", "minutes")

    fig.suptitle(f"{len(tasks)} configs on {len(tasks)} GPUs at once (job array {a.array}) vs one after another on one "
                 f"GPU (job {a.sequential})", x=0.01, y=0.985, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, f"Slurm accounting (sacct); queue waiting before the first start is left out. Some array tasks "
             f"started later because no GPU was free yet; had all {len(tasks)} started at once: {ideal:.2f}× "
             f"(sequential run time / longest task, {par['longest']:.1f} min). Each config's results are identical in "
             f"both modes.", fontsize=7, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.17, wspace=0.18)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"parallel_jobs.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    with open(out / "parallel_jobs.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["job", "config", "node", "start_min", "end_min", "run_min"])
        for k in order:
            t = tasks[k]
            wr.writerow([t["id"], names.get(k, ""), t["node"], f"{pm(t['start']):.2f}", f"{pm(t['end']):.2f}",
                         f"{t['elapsed'] / 60:.2f}"])
        wr.writerow([seq["id"], "all (sequential)", seq["node"], "0.00", f"{sq['run']:.2f}", f"{sq['run']:.2f}"])
    print(f"array: first start to last end {par['run']:.1f} min, longest task {par['longest']:.1f} min, GPU {par['gpu']:.1f} min")
    print(f"sequential: {sq['run']:.1f} min")
    print(f"speed-up: {sq['run'] / par['run']:.2f}x; {ideal:.2f}x if all had started at once; "
          f"GPU time {100 * (par['gpu'] / sq['gpu'] - 1):+.1f}%")
    print(f"written: {out / 'parallel_jobs.png'}, .pdf, parallel_jobs.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
