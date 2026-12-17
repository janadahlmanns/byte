#!/usr/bin/env python3
"""VRAM sweep (plan Step 20c, tests/width_probe.py --vram-gib): seconds per generation
against the emulated card size, per GPU, one line per neuron count.

Each report folder holds the probe's vram.csv (and, from the TinyGPU job, nvidia-smi.txt).
"Card size" is what the width rule is told the card has; the batch width follows from
it, everything else (compute, bandwidth, code) is the real GPU's. Rows marked "all runs
fit (not rerun)" repeat the first size at which all runs fit.

  (a), (b), ...  one panel per GPU: seconds per generation (log), one line per n; hollow
                 markers where all runs fit; the fastest size per n enlarged
  last panel     every GPU, each n's time relative to its own fastest size (1 = fastest):
                 where a card stops gaining from more memory, and where wider gets slower

Output: vram.png / .pdf, vram.csv (GPU, n, size, seconds, relative, best).

Usage
-----
    python -m analysis.plot_vram data/runtime_reports/<..._vram> [<more>] --out analysis/out/vram
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analysis.plot_neuron_scaling import INK, INK2, NRAMP, SURFACE, _style

# The production large run on the A100 (job 1863413) used the full card's width: the
# rule's choice at the card's own size. Marked in the A100 panel.
PRODUCTION_NOTE = {"A100": (50, "width of the 150-generation large run")}


def gpu_name(report):
    """Short GPU name from nvidia-smi.txt, else from the folder name."""
    p = Path(report) / "nvidia-smi.txt"
    if p.exists():
        lines = [ln for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("name")]
        if lines:
            name = lines[0].split(",")[0].strip()
            return name.replace("NVIDIA ", "").replace("GeForce ", ""), name
    folder = Path(report).name
    for key in ("A100", "RTX-3070", "RTX-3080", "V100", "H100"):
        if key in folder:
            return key.replace("-", " "), key.replace("-", " ")
    raise SystemExit(f"ERROR: {folder}: no nvidia-smi.txt and no known GPU in the folder name")


def load(report):
    """{n: [(size, seconds or None, all_runs_fit, measured)]} from vram.csv; rows 'not rerun'
    take the seconds of the first size at which all runs fit."""
    rows = list(csv.DictReader(open(Path(report) / "vram.csv", newline="")))
    if not rows:
        raise SystemExit(f"ERROR: {report}: vram.csv is empty")
    bad = [r for r in rows if r["status"] == "ok" and r["lifespans_identical"] != "True"]
    if bad:
        raise SystemExit(f"ERROR: {report}: lifespans differ between widths at n = {sorted({r['n'] for r in bad})} "
                         f"(width must only change scheduling)")
    out = {}
    for r in rows:
        n, size, fit = int(r["n"]), float(r["vram_gib"]), r["all_runs_fit"] == "True"
        if r["status"] == "ok":
            out.setdefault(n, []).append((size, float(r["seconds"]), fit, True))
        elif r["status"].startswith("all runs fit"):
            prev = [p for p in out.get(n, []) if p[2] and p[3]]
            if not prev:
                raise SystemExit(f"ERROR: {report}: n = {n}, {size} GiB 'not rerun' without a measured all-fit row")
            out[n].append((size, prev[0][1], True, False))
        else:
            out.setdefault(n, []).append((size, None, fit, False))
    return out


def best(points):
    meas = [p for p in points if p[1] is not None and p[3]]
    return min(meas, key=lambda p: p[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"ERROR: {out} exists and is not empty; pick a new folder")
    gpus = []
    for r in a.reports:
        short, full = gpu_name(r)
        gpus.append((short, full, load(r)))
    order = {"A100": 0}
    gpus.sort(key=lambda g: (order.get(g[0].split()[0], 1), g[0]))
    all_n = sorted({n for _, _, d in gpus for n in d})
    if len(all_n) > len(NRAMP):
        raise SystemExit(f"ERROR: {len(all_n)} neuron counts, the ramp has {len(NRAMP)} colours")
    color = {n: NRAMP[i + len(NRAMP) - len(all_n)] for i, n in enumerate(all_n)}
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    k = len(gpus)
    fig, axes = plt.subplots(1, k + 1, figsize=(5.2 * (k + 1), 5.6), facecolor=SURFACE)
    ticks = [2, 3, 4, 6, 8, 12, 16, 24, 32, 40]
    lo = min(p[1] for _, _, d in gpus for pts in d.values() for p in pts if p[1])
    hi = max(p[1] for _, _, d in gpus for pts in d.values() for p in pts if p[1])
    rows_csv = []
    for i, (short, full, data) in enumerate(gpus):
        ax = axes[i]
        maxsize = max(p[0] for pts in data.values() for p in pts)
        for n in sorted(data):
            pts = [p for p in data[n] if p[1] is not None]
            x, y = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(x, y, color=color[n], linewidth=2)
            for p in pts:
                ax.plot(p[0], p[1], marker="o", markersize=5, color=color[n],
                        markerfacecolor=SURFACE if p[2] else color[n], markeredgewidth=1.5)
            b = best(data[n])
            ax.plot(b[0], b[1], marker="o", markersize=10, color=color[n], markerfacecolor=color[n],
                    markeredgecolor=INK, markeredgewidth=1.2, zorder=5)
            ax.text(x[-1] * 1.06, y[-1], f"n = {n}", va="center", fontsize=8, color=INK)
            for p in data[n]:
                rows_csv.append([short, n, p[0], "" if p[1] is None else f"{p[1]:.3f}",
                                 "" if p[1] is None else f"{p[1] / b[1]:.4f}", int(p == b), int(p[2]), int(p[3])])
        note = next((v for key, v in PRODUCTION_NOTE.items() if key in short), None)
        if note and note[0] in data:
            last = [p for p in data[note[0]] if p[1] is not None][-1]
            b = best(data[note[0]])
            ax.annotate(f"{note[1]}:\n+{100 * (last[1] / b[1] - 1):.0f}% vs the fastest size",
                        xy=(last[0], last[1]), xytext=(last[0] * 0.33, last[1] * 1.9), fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle="->", color=INK2, linewidth=0.8))
        ax.set_xscale("log")
        ax.set_yscale("log")
        xt = [t for t in ticks if t <= maxsize / 1.25] + [maxsize]      # no tick crowding the card's own size
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:g}" if t in ticks else f"{t:.1f}\n(card)" for t in xt])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(1.8, maxsize * 1.6)
        ax.set_ylim(lo * 0.8, hi * 1.5)
        ax.set_yticks([v for v in (1, 2, 5, 10, 20, 50, 100) if lo * 0.8 <= v <= hi * 1.5])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        _style(ax, f"({chr(97 + i)}) {short}", "card size the width rule sees (GiB, log)",
               "seconds per generation (log)")

    ax = axes[k]
    styles = ["-", "--", ":", "-."]
    for j, (short, _, data) in enumerate(gpus):
        for n in sorted(data):
            pts = [p for p in data[n] if p[1] is not None and p[3]]       # measured points only
            b = best(data[n])
            ax.plot([p[0] for p in pts], [p[1] / b[1] for p in pts], color=color[n], linewidth=1.8,
                    linestyle=styles[j % len(styles)])
    ax.axhline(1, color=INK2, linewidth=0.8)
    ax.axhline(1.05, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(1.9, 1.052, "5% slower", fontsize=7, color=INK2, va="bottom")
    ax.set_xscale("log")
    maxall = max(p[0] for _, _, d in gpus for pts in d.values() for p in pts)
    ax.set_xticks([t for t in ticks if t <= maxall * 1.01])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(1.8, maxall * 1.15)
    ax.legend(handles=[Line2D([], [], color=INK, linestyle=styles[j % len(styles)], label=g[0]) for j, g in enumerate(gpus)]
              + [Line2D([], [], color=color[n], linewidth=2.5, label=f"n = {n}") for n in all_n],
              fontsize=7.5, frameon=False, labelcolor=INK, loc="upper center", ncol=2)
    _style(ax, f"({chr(97 + k)}) Relative to each n's fastest size (measured points)", "card size the width rule sees (GiB, log)",
           "time / fastest time")
    ax.set_ylim(0.95, max(r for r in [float(x[4]) for x in rows_csv if x[4]]) * 1.12)

    fig.suptitle("VRAM sweep: one generation (260 genomes × 300 runs) at each card size the width rule is given",
                 x=0.01, y=0.99, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.01, 0.01,
             "Emulated on each real card (tests/width_probe.py --vram-gib): only the batch width changes; compute and "
             "bandwidth are the card's own. Lifespans identical at every size. Filled marker: measured; hollow: all runs "
             "fit; large: fastest size per n.\nThe rule's estimate is ~3x the memory really used: e.g. the A100's "
             "fastest n = 50 point (10 GiB to the rule) reserved 3.1 GB. One generation per point. Data: vram.csv.",
             fontsize=7, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.2, wspace=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"vram.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    with open(out / "vram.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gpu", "n", "vram_gib", "seconds", "relative_to_fastest", "fastest", "all_runs_fit", "measured"])
        w.writerows(rows_csv)
    for short, _, data in gpus:
        print(short)
        for n in sorted(data):
            b = best(data[n])
            last = [p for p in data[n] if p[1] is not None][-1]
            first = [p for p in data[n] if p[1] is not None][0]
            print(f"  n = {n:2d}: fastest {b[1]:7.2f} s at {b[0]:g} GiB; smallest size {first[1] / b[1]:.2f}x; "
                  f"largest size {last[1] / b[1]:.2f}x")
    print(f"written: {out / 'vram.png'}, .pdf, vram.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
