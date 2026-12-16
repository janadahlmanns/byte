#!/usr/bin/env python3
"""float32 vs float64 as a bar chart (plan_evotorch.md, Step 36; tests/dtype_probe.py).

One panel per brain size: µs per worm-tick (median of the timed passes) for float32 and
float64, at each dtype's own width rule and at the common width, labelled with seconds
per generation, the factor against float32 and the width. Disturbed variants are refused
(the probe marks them); a report without a variant is refused.

Usage
-----
    python -m analysis.plot_dtype data/runtime_reports/<time>_<gpu>_dtype --out analysis/out/<new folder>
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from analysis.plot_neuron_scaling import INK, INK2, SERIES, SURFACE, _style

KINDS = (("rule", "own width"), ("same", "common width"))
DTYPES = (("float32", "f32", SERIES[0]), ("float64", "f64", SERIES[1]))


class DtypePlotError(ValueError):
    pass


def load(report):
    report = Path(report)
    rows = list(csv.DictReader(open(report / "summary.csv", newline="")))
    meta = json.loads((report / "probe.json").read_text())
    by = {}
    for r in rows:
        if r["disturbance"]:
            raise DtypePlotError(f"{r['variant']} at n = {r['n']} was disturbed ({r['disturbance']}); rerun it")
        by[(int(r["n"]), r["variant"])] = r
    ns = sorted({n for n, _v in by})
    for n in ns:
        for kind, _l in KINDS:
            for _d, short, _c in DTYPES:
                if (n, f"{short}_{kind}") not in by:
                    raise DtypePlotError(f"n = {n}: variant {short}_{kind} missing from {report}")
    return ns, by, meta


def draw(ns, by, meta, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, len(ns), figsize=(6.2 * len(ns), 4.8), facecolor=SURFACE, squeeze=False)
    for ax, n in zip(axes[0], ns):
        top = 0.0
        for k, (kind, klabel) in enumerate(KINDS):
            for j, (dname, short, col) in enumerate(DTYPES):
                r = by[(n, f"{short}_{kind}")]
                us = float(r["us_per_run_tick"])
                x = k + (j - 0.5) * 0.38
                ax.bar(x, us, 0.34, color=col, linewidth=0)
                txt = f"{float(r['seconds']):.2f} s/gen"
                if dname == "float64":
                    txt += f"\n×{float(r['ratio_us_per_tick']):.2f}"
                txt += f"\nwidth {int(r['width']):,}"
                ax.text(x, us * 1.02, txt, ha="center", va="bottom", fontsize=7.5, color=INK)
                top = max(top, us)
        ax.set_xticks(range(len(KINDS)))
        ax.set_xticklabels([l for _k, l in KINDS], fontsize=9)
        ax.set_ylim(0, top * 1.38)
        p = meta["points"][str(n)] if str(n) in meta["points"] else meta["points"][n]
        _style(ax, f"n = {n} ({p['P']} genomes × {p['R']} runs)", "", "µs per worm-tick")
    axes[0][0].legend(handles=[Patch(color=c, label=d) for d, _s, c in DTYPES], fontsize=8, frameon=False,
                      labelcolor=INK, loc="upper left")
    fig.suptitle(f"float32 vs float64 on the {meta['gpu']}", x=0.01, ha="left", fontsize=11, color=INK,
                 fontweight="bold")
    agree = ", ".join(f"{100 * float(v['lifespans_agree']):.1f}% (n = {k})" for k, v in meta["points"].items())
    fig.text(0.01, 0.01,
             f"One generation, the same genomes and seeds for both types, median of {meta['repeats']} passes, "
             f"torch.compile {'on' if meta.get('compile', True) else 'off'}, code {meta['code']}. Own width: each "
             f"type's width rule (float64 needs twice the memory per run); common width: the smaller of the two, "
             f"which isolates the arithmetic. ×: float64 / float32 per worm-tick. Lifespans equal between the "
             f"types: {agree}. Data: tests/dtype_probe report.",
             fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    written = []
    for ext in ("png", "pdf"):
        fig.savefig(out / f"dtype.{ext}", dpi=200, facecolor=SURFACE)
        written.append(out / f"dtype.{ext}")
    plt.close(fig)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise DtypePlotError(f"{out} exists and is not empty; choose a new folder")
    ns, by, meta = load(a.report)
    out.mkdir(parents=True, exist_ok=True)
    written = draw(ns, by, meta, out)
    for n in ns:
        for kind, kl in KINDS:
            f32, f64 = by[(n, f"f32_{kind}")], by[(n, f"f64_{kind}")]
            print(f"  n = {n:2d} {kl:13s} float32 {float(f32['us_per_run_tick']):8.2f} us/tick, float64 "
                  f"{float(f64['us_per_run_tick']):8.2f} us/tick  x{float(f64['ratio_us_per_tick']):.2f}")
    print("written: " + ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DtypePlotError as e:
        sys.exit(f"ERROR: {e}")
