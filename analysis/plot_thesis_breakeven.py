#!/usr/bin/env python3
"""Thesis Figure 4.3: break-even of the GPU code against the optimized CPU code, lookup
config (plan_evotorch.md, Step 37c).

Two panels side by side, x = runs per generation = P x R:
  (a) seconds per whole EA generation (mutation + evaluation + selection + HDF5),
      median of generations 1-3, IQR as error bars;
  (b) total wall time of each config's 4-generation run (start-up, compile, all
      generations).
Series: Optimized CPU code, GPU, consumer (RTX 3070). The crossings (or the statement
that there is none) are computed here, interpolated log-log between measured points, and
written into the caption, since a reader would otherwise look for a crossing in (a).

Reads the break-even report folder(s) through analysis.plot_breakeven.load_report, with
the same checks (one machine, both backends at every P, configs equal beyond the
backend, Step 18 compile fix, no disturbed point unless --include-disturbed).

Usage
-----
    python -m analysis.plot_thesis_breakeven data/runtime_reports/<report> [...] \\
        --out analysis/out/<new folder> [--family lookup]
"""

import argparse
import csv
import sys
from pathlib import Path

import analysis.plot_breakeven as PB
import analysis.plot_scaling as PS
import analysis.thesis_style as TS

SERIES = (("scalar", "optimized_cpu"), ("cuda", "gpu_consumer"))


class ThesisBreakevenError(ValueError):
    pass


def collect(reports, family, include_disturbed):
    machines, points = {}, []
    for r in reports:
        (machine, _host), pts, excl = PB.load_report(r, include_disturbed)
        machines.setdefault(machine, []).append(Path(r).name)
        for name, why in excl:
            if name.startswith(f"breakeven_{family}_"):
                print(f"  EXCLUDED {name}: {why}")
        points += [p for p in pts if p["family"] == family]
    if len(machines) > 1:
        raise ThesisBreakevenError("reports from more than one kind of machine: " + "; ".join(machines))
    if not points:
        raise ThesisBreakevenError(f"no usable breakeven_{family} point in the given reports")
    PB.check_pairs(points)
    runs = {int(PS._get(p["cfg"], "experiment.n_runs")) for p in points}
    if len(runs) != 1:
        raise ThesisBreakevenError(f"breakeven_{family}: runs per genome differ between configs: {sorted(runs)}")
    gens = {int(PS._get(p["cfg"], "experiment.evolutionary_algorithm.num_generations")) for p in points}
    if len(gens) != 1:
        raise ThesisBreakevenError(f"breakeven_{family}: generation counts differ: {sorted(gens)}")
    machine = next(iter(machines))
    for be, v in SERIES:
        TS.version_of(be, machine)          # refuses a machine without a thesis version
    Ps, s = PB.series(points, family)
    return machine, runs.pop(), gens.pop(), Ps, s


def crossing_text(xs, cpu, gpu, what):
    """Where GPU and CPU curves cross (x interpolated log-log), or that they do not."""
    speedup = [a / b for a, b in zip(cpu, gpu)]
    found, _txt = PB.crossings(xs, speedup)
    if found:
        return f"in {what}, the curves cross at ≈ {', '.join(f'{x:,.0f}' for x in found)} runs per generation " \
               f"(interpolated)", found
    if all(sp > 1 for sp in speedup):
        return f"in {what}, the curves do not cross: the GPU is faster at every measured size", []
    return f"in {what}, the curves do not cross: the CPU code is faster at every measured size", []


def caption(machine, R, gens, Ps, s, cross_a, cross_b):
    xs = [P * R for P in Ps]
    workers = sorted({p["workers"] for p in s["scalar"]})
    cache = sorted({p["cache"] for p in s["cuda"]})
    if workers == [""] or len(workers) != 1:
        raise ThesisBreakevenError(f"CPU worker counts missing or differing between configs: {workers}")
    text = (f"Break-even of the GPU code (RTX 3070) against the optimized CPU code, lookup config (n = 11, "
            f"R = {R} runs per genome, P = {Ps[0]} to {Ps[-1]} genomes, i.e. {xs[0]:,} to {xs[-1]:,} runs per "
            f"generation; log scales). (a) Seconds per whole EA generation (mutation, evaluation, selection and "
            f"saving), median of generations 1-{gens - 1}; error bars: interquartile range. (b) Total wall time "
            f"of the {gens}-generation run, including start-up and, on the GPU, compilation")
    if len(cache) == 1 and cache[0]:
        text += f" (compile cache {cache[0]} at the start)"
    text += (f". {cross_a[0][0].upper()}{cross_a[0][1:]}; {cross_b[0]}. "
             f"CPU code: {workers[0].replace('processes', 'worker processes')}. Machine: {TS.threads(machine)}.")
    return text


def draw(Ps, R, s, out, caption_text):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    xs = [P * R for P in Ps]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), facecolor="white")
    for ax, panel, ylabel in ((axes[0], "a", "seconds per EA generation (log)"),
                              (axes[1], "b", "total wall time, s (log)")):
        ys = []
        for be, v in SERIES:
            st = TS.series_style(v)
            if panel == "a":
                q = [p["whole_q"] for p in s[be]]
                med = [x[1] for x in q]
                ax.errorbar(xs, med, yerr=[[m - x[0] for m, x in zip(med, q)], [x[2] - m for m, x in zip(med, q)]],
                            capsize=3, elinewidth=1.2, **st)
                ys += [x[0] for x in q] + [x[2] for x in q]
            else:
                w = [p["wall"] for p in s[be]]
                ax.plot(xs, w, **st)
                ys += w
        TS.thesis_axes(ax, "runs per generation (log)", ylabel, panel)
        TS.plain_log(ax, "x", xs[0] * 0.8, xs[-1] * 1.25, ticks=xs)
        TS.plain_log(ax, "y", min(ys) * 0.8, max(ys) * 1.25)
    axes[0].legend(handles=[Line2D([], [], label=TS.VERSIONS[v][0], **TS.series_style(v)) for _b, v in SERIES],
                   fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout(w_pad=3)
    files = TS.save(fig, out, "fig_4_3_breakeven", caption_text)
    plt.close(fig)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--family", default="lookup", choices=sorted(PB.FAMILIES))
    ap.add_argument("--include-disturbed", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise ThesisBreakevenError(f"{out} exists and is not empty; choose a new folder")
    machine, R, gens, Ps, s = collect(a.reports, a.family, a.include_disturbed)
    xs = [P * R for P in Ps]
    cross_a = crossing_text(xs, [p["whole_q"][1] for p in s["scalar"]], [p["whole_q"][1] for p in s["cuda"]], "(a)")
    cross_b = crossing_text(xs, [p["wall"] for p in s["scalar"]], [p["wall"] for p in s["cuda"]], "(b)")
    text = caption(machine, R, gens, Ps, s, cross_a, cross_b)
    files = draw(Ps, R, s, out, text)
    with open(out / "fig_4_3_breakeven.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["P", "runs_per_generation", "cpu_whole_gen_s_median", "cpu_q1", "cpu_q3", "gpu_whole_gen_s_median",
                    "gpu_q1", "gpu_q3", "cpu_wall_s", "gpu_wall_s"])
        for i, P in enumerate(Ps):
            a_, b_ = s["scalar"][i], s["cuda"][i]
            w.writerow([P, P * R, *(f"{v:.4f}" for v in (a_["whole_q"][1], a_["whole_q"][0], a_["whole_q"][2])),
                        *(f"{v:.4f}" for v in (b_["whole_q"][1], b_["whole_q"][0], b_["whole_q"][2])),
                        f"{a_['wall']:.2f}", f"{b_['wall']:.2f}"])
    print(text)
    print("written: " + ", ".join(str(f) for f in files) + f", {out / 'fig_4_3_breakeven.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ThesisBreakevenError, PB.BreakevenError, TS.ThesisStyleError) as e:
        sys.exit(f"ERROR: {e}")
