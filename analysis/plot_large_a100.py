#!/usr/bin/env python3
"""The large config on the A100: all 150 generations as measured (`shared` mutation), and
the estimate with `per_child` mutation (plan_evotorch.md R5, Step 27).

Inputs:
  - the 150-generation run (run_selected report of job 1863413, `mutation_rng: shared`):
    generations.csv with simulate_s, warmup_s, genomes_s (mutation), select_save_s
  - the per_child check (analysis/out/large_mutation_a100/mutation_rng.csv, from job
    1878317: shared and per_child, generations 1-5, same machine type)

The estimate, per generation g >= 1: the measured run with its mutation time scaled by
  f = median(per_child mutation) / median(shared mutation)   (gens 1-5 of the check)
and everything else as measured. The band uses the smallest and largest per-generation
ratio of the check. Generation 0 (creating the random genomes) is kept as measured: the
check created them in 4.4 s in both modes, so that speed-up is not per_child's.

What the estimate cannot know: per_child draws other random numbers for the children, so
the evolution and its lifespans differ from the measured run (run-ticks of the check
differ by 1-2% from generation 1). The estimate keeps the measured run's simulation.

CPU estimates, panel (c) (user, 2026-11-19: "include the estimated times for the original
code and the tensor cpu code"): the same 150 generations' work (the measured run's
worm-ticks) at the per-tick cost measured at n = 50 on the uni PC (i7-12700, 20 threads;
--cpu-report, the Step 30 CPU baseline, generations 1+):
  - tensor-CPU code and today's scalar code: simulate_s / run-ticks of their own runs;
  - the original code (8e17e694c7): today's scalar x the ratio of seconds per generation
    at n = 50 in the version runs (--versions-csv, original vs today's scalar, P = 2).
Simulation only: the EA's own time (well under 1% of these totals) is left out.

Output (--out): large_a100.png / .pdf, c_machines.png / .pdf (panel (c) on its own),
large_a100.csv (per generation, measured and estimated), totals.csv.

Usage
-----
    python -m analysis.plot_large_a100 \\
        data/runtime_reports/2026-11-04_22-40-16_NVIDIA-A100-SXM4-40GB_job1863413 \\
        analysis/out/large_mutation_a100/mutation_rng.csv \\
        --cpu-report data/runtime_reports/2026-11-16_15-15-23_NVIDIA-GeForce-RTX-3070 \\
        --versions-csv analysis/out/versions/versions.csv \\
        --tinyfat-report data/runtime_reports/2026-11-16_17-29-45_AMD-EPYC-7502-32-Core-Processor_job1614522 \\
        --gpu3070-generations analysis/large_run_2026-10-29/generations.csv --check-job 1878317 \\
        --out <new folder>

Also writes the thesis figure (panels (a) and (b), thesis style): fig_large_a100.png / .pdf
and fig_large_a100_caption.txt.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import analysis.plot_scaling as PS
from analysis.plot_neuron_scaling import INK, INK2, SERIES, SURFACE, _style


def load_run(report):
    report = Path(report)
    machine = PS.machine_of(json.loads((report / "system.json").read_text()))[0]
    summ = list(csv.DictReader(open(report / "summary.csv", newline="")))
    if len(summ) != 1 or summ[0]["status"] != "ok":
        raise SystemExit(f"ERROR: {report.name}: expected one config with status ok")
    rows = list(csv.DictReader(open(report / "generations.csv", newline="")))
    gen = np.array([int(r["generation"]) for r in rows])
    if not np.array_equal(gen, np.arange(len(rows))):
        raise SystemExit(f"ERROR: {report.name}: generations are not 0..{len(rows) - 1}")
    f = lambda k: np.array([float(r[k]) for r in rows])   # noqa: E731
    return dict(machine=machine, gen=gen, sim=f("simulate_s"), warm=f("warmup_s"), mut=f("genomes_s"),
                sel=f("select_save_s"), run_ticks=f("run_ticks"), wall=float(summ[0]["wall_s"]),
                config=summ[0]["config"])


def load_factor(mutation_csv):
    rows = list(csv.DictReader(open(mutation_csv, newline="")))
    by = {m: {int(r["generation"]): float(r["mutation_s"]) for r in rows if r["mode"] == m}
          for m in ("shared", "per_child")}
    if not by["shared"] or set(by["shared"]) != set(by["per_child"]):
        raise SystemExit(f"ERROR: {mutation_csv}: needs shared and per_child for the same generations")
    gens = sorted(by["shared"])
    ratios = [by["per_child"][g] / by["shared"][g] for g in gens]
    f = float(np.median([by["per_child"][g] for g in gens]) / np.median([by["shared"][g] for g in gens]))
    return dict(f=f, lo=min(ratios), hi=max(ratios), gens=gens,
                shared_med=float(np.median([by["shared"][g] for g in gens])),
                per_child_med=float(np.median([by["per_child"][g] for g in gens])))


def load_cpu(report, versions_csv=None):
    """µs per worm-tick at n = 50 on the CPU (generations 1+) of the scalar and the
    tensor-CPU code in one CPU-baseline report; with versions_csv also the original code's
    factor over today's scalar code."""
    report = Path(report)
    machine = PS.machine_of(json.loads((report / "system.json").read_text()))[0]
    rows = [r for r in csv.DictReader(open(report / "generations.csv", newline=""))
            if "n50" in r["config"] and int(r["generation"]) >= 1]
    us = {}
    for kind, ticks in (("scalar", "ea_run_ticks"), ("cpu", "run_ticks")):
        rr = [r for r in rows if r["config"].startswith(f"cpu_baseline_n50_{kind} ")]
        if not rr or not all(r.get(ticks) and r.get("simulate_s") for r in rr):
            raise SystemExit(f"ERROR: {report.name}: no n = 50 {kind} generations with {ticks} and simulate_s")
        us[kind] = 1e6 * sum(float(r["simulate_s"]) for r in rr) / sum(float(r[ticks]) for r in rr)
        us[f"{kind}_gens"] = len(rr)
    us["machine"] = machine
    if versions_csv is None:
        return us
    v = {r["job"]: r for r in csv.DictReader(open(versions_csv, newline=""))}
    o, h = v.get("n50_P2_orig_scalar"), v.get("n50_P2_head_scalar")
    if not (o and h and o["usable"] == "True" and h["usable"] == "True"):
        raise SystemExit(f"ERROR: {versions_csv}: needs usable n50_P2_orig_scalar and n50_P2_head_scalar")
    us["orig_factor"] = float(o["median_s_per_gen"]) / float(h["median_s_per_gen"])
    us["orig_s"], us["head_s"] = float(o["median_s_per_gen"]), float(h["median_s_per_gen"])
    return us


def load_3070(gen_csv, run):
    """The RTX 3070's simulation time relative to the A100's, over the generations both
    ran (the uni PC run of 29 Oct, 33 generations, identical run-ticks): sum of the 3070's
    evaluator seconds / sum of the A100's (warm-up included in both), generations 1+."""
    rows = list(csv.DictReader(open(gen_csv, newline="")))
    g = [int(r["generation"]) for r in rows if int(r["generation"]) >= 1]
    t3070 = {int(r["generation"]): float(r["evaluator_s"]) for r in rows}
    ticks = {int(r["generation"]): int(r["run_ticks"]) for r in rows}
    a100 = run["sim"] + run["warm"]
    bad = [k for k in g if ticks[k] != int(run["run_ticks"][k])]
    if bad:
        raise SystemExit(f"ERROR: {gen_csv}: run-ticks differ from the A100 run in generations {bad[:5]}")
    return dict(ratio=sum(t3070[k] for k in g) / sum(a100[k] for k in g), gens=(g[0], g[-1]))


def estimate(run, factor):
    """Per-generation mutation and total, measured and with per_child (f, lo, hi)."""
    other = run["warm"] + run["sel"]
    meas = run["sim"] + run["mut"] + other
    est = {}
    for k in ("f", "lo", "hi"):
        mut = run["mut"] * np.where(run["gen"] >= 1, factor[k], 1.0)
        est[k] = dict(mut=mut, total=run["sim"] + mut + other)
    return other, meas, est


def draw_machines(dx, totals, ref_h, title="(c) The same 150 generations, other machines and code"):
    """Panel (c): hours for the 150 generations per machine and code, log scale; × = vs
    `ref_h` (the A100 per_child estimate). Used by the four-panel figure and on its own."""
    from matplotlib.patches import Patch
    ys, y, last = [], 0, None
    for grp, *_ in totals:
        if grp != last and last is not None:
            y += 0.6
        ys.append(y)
        y += 1
        last = grp
    for yy, (grp, lab, h, kind, gpu) in zip(ys, totals):
        col = SERIES[0] if gpu else INK2
        dx.barh(yy, h, 0.7, color=col if kind == "measured" else SURFACE, edgecolor=col,
                hatch=None if kind == "measured" else "////", linewidth=1.2)
        txt = f"{h:,.1f} h" if h < 100 else f"{h:,.0f} h = {h / 24:.0f} days"
        dx.text(h * 1.15, yy, txt + ("" if lab.startswith("A100") else f"  ({h / ref_h:.0f}×)"),
                va="center", fontsize=7, color=INK)
    for grp in dict.fromkeys(t[0] for t in totals):
        first = ys[[t[0] for t in totals].index(grp)]
        name = {"TinyGPU": "TinyGPU: A100 + EPYC 7662", "uni PC": "uni PC: RTX 3070 + i7-12700",
                "TinyFat": "TinyFat: EPYC 7502, 64 cores"}[grp]
        dx.text(1.05, first - 0.62, name, fontsize=7.5, color=INK, fontweight="bold", va="center")
    dx.set_xscale("log")
    dx.set_xlim(1, max(t[2] for t in totals) * 80)
    dx.set_yticks(ys)
    dx.set_yticklabels([t[1] for t in totals], fontsize=7)
    dx.set_ylim(ys[-1] + 0.7, -1.2)
    dx.legend(handles=[Patch(color=SERIES[0], label="GPU, measured"),
                       Patch(facecolor=SURFACE, edgecolor=SERIES[0], hatch="////", label="GPU, estimate"),
                       Patch(facecolor=SURFACE, edgecolor=INK2, hatch="////", label="CPU, estimate")],
              fontsize=6.5, frameon=False, labelcolor=INK, loc="upper right")
    _style(dx, title, "hours (log; × = vs A100 per_child)", "")


# Thesis figure (plan_evotorch.md, Step 37; user, 2026-12-14): panels (a) and (b) only,
# white, no title or footer (-> caption). Simulation in the A100's version colour; mutation
# in purple, a colour no code version uses; the rest light grey (user, 2026-12-14).
THESIS_SIM = "#E8A33D"
THESIS_MUT = "#5B3F95"
THESIS_OTHER = "#BDBDBD"
THESIS_SEQ = "sequential mutation (measured)"
THESIS_PAR = "parallel mutation (estimate)"


def thesis_caption(run, fac, tot_m, tot_e, tot_lo, tot_hi, report, check_job=None):
    H = 3600
    job = lambda path: next((part[3:] for part in Path(path).name.split("_") if part.startswith("job")), None)  # noqa: E731
    jm, jc = job(report), check_job
    n_gen = len(run["gen"])
    return (f"The large config (n = 50, P = 1000, R = 300) on the A100: {n_gen} generations. "
            f"(a) Seconds per generation, measured with sequential mutation (stacked: simulation; mutation, in "
            f"generation 0 the creation of the genomes; compile warm-up, selection and saving), and the estimate "
            f"with parallel mutation (black line). (b) Totals over all {n_gen} generations: measured "
            f"{tot_m / H:.2f} h, estimated with parallel mutation {tot_e / H:.2f} h "
            f"(-{100 * (1 - tot_e / tot_m):.0f}%; range {tot_lo / H:.2f}-{tot_hi / H:.2f} h). "
            f"Estimate: the mutation time of generations 1-{n_gen - 1} times {fac['f']:.3f}, the ratio parallel / "
            f"sequential of the median mutation time in a separate check on the same machine type (generations "
            f"{fac['gens'][0]}-{fac['gens'][-1]}: {fac['shared_med']:.1f} s -> {fac['per_child_med']:.1f} s; the "
            f"range uses the smallest and largest per-generation ratio); everything else as measured. Parallel "
            f"mutation draws other random numbers for the children, so its evolution would differ from the measured "
            f"run (agent-steps -1 to -2% in generations 1-5 of the check); the estimate keeps the measured "
            f"simulation. Machine: {threads_of(run['machine'])}. "
            + (f"Measured run: job {jm}" if jm else "Measured run") + (f"; check: job {jc}." if jc else "."))


def threads_of(machine):
    import analysis.thesis_style as TS
    return TS.threads(machine)


def draw_thesis(run, est, other, meas, out, caption):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import analysis.thesis_style as TS
    H = 3600
    fig = plt.figure(figsize=(11, 7.2), facecolor="white")
    # Own margins per panel: (b)'s bar labels need a wide left margin, (a) does not.
    ax = fig.add_axes((0.075, 0.47, 0.905, 0.49))
    cx = fig.add_axes((0.215, 0.08, 0.765, 0.27))
    g = run["gen"]
    ax.bar(g, run["sim"], 0.8, color=THESIS_SIM, linewidth=0)
    ax.bar(g, run["mut"], 0.8, bottom=run["sim"], color=THESIS_MUT, linewidth=0)
    ax.bar(g, other, 0.8, bottom=run["sim"] + run["mut"], color=THESIS_OTHER, linewidth=0)
    ax.step(g, est["f"]["total"], where="mid", color="black", linewidth=1.6)
    ax.set_xlim(-1, len(g))
    ax.set_ylim(0, meas.max() * 1.25)
    TS.thesis_axes(ax, "generation", "seconds per generation", "a")
    ax.legend(handles=[Patch(color=THESIS_SIM, label="simulation"),
                       Patch(color=THESIS_MUT, label="mutation: sequential (measured); generation 0: creating the genomes"),
                       Patch(color=THESIS_OTHER, label="compile warm-up, selection, saving"),
                       Line2D([], [], color="black", linewidth=1.6, label=f"whole generation with {THESIS_PAR}")],
              fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    rows = [(THESIS_SEQ, run["sim"].sum(), run["mut"].sum(), other.sum()),
            (THESIS_PAR, run["sim"].sum(), est["f"]["mut"].sum(), other.sum())]
    tot_m = rows[0][1] + rows[0][2] + rows[0][3]
    for i, (_lab, s_, m, o) in enumerate(rows):
        cx.barh(i, s_ / H, 0.55, color=THESIS_SIM, edgecolor="white", linewidth=1.5)
        cx.barh(i, m / H, 0.55, left=s_ / H, color=THESIS_MUT, edgecolor="white", linewidth=1.5)
        cx.barh(i, o / H, 0.55, left=(s_ + m) / H, color=THESIS_OTHER, edgecolor="white", linewidth=1.5)
        t = (s_ + m + o) / H
        cx.text(t + 0.12, i, f"{t:.2f} h" + ("" if i == 0 else f"  (−{100 * (1 - (s_ + m + o) / tot_m):.0f}%)"),
                va="center", fontsize=9.5, color="black")
        cx.text(s_ / H / 2, i, f"simulation {s_ / H:.2f} h", va="center", ha="center", fontsize=9, color="black")
        cx.text((s_ + m / 2) / H, i + 0.42, f"mutation {m / H:.2f} h", va="center", ha="center", fontsize=8.5,
                color="black")
    cx.set_yticks(range(len(rows)))
    cx.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    cx.invert_yaxis()
    cx.set_xlim(0, tot_m / H * 1.25)
    cx.set_ylim(len(rows) - 0.3, -0.6)
    TS.thesis_axes(cx, f"hours for all {len(g)} generations", "", "b")
    cx.grid(False, axis="y")
    cx.grid(True, axis="x", color=TS.GRID, linewidth=0.6)
    cx.set_axisbelow(True)
    ax.set_axisbelow(True)
    files = TS.save(fig, out, "fig_large_a100", caption)
    plt.close(fig)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report", help="the 150-generation run_selected report (shared mutation)")
    ap.add_argument("mutation_csv", help="analysis/out/large_mutation_a100/mutation_rng.csv")
    ap.add_argument("--cpu-report", required=True, help="the Step 30 uni PC CPU-baseline report (n = 50 cases)")
    ap.add_argument("--versions-csv", required=True, help="analysis/out/versions/versions.csv (original vs today)")
    ap.add_argument("--tinyfat-report", required=True, help="the TinyFat CPU-baseline report (n = 50 cases)")
    ap.add_argument("--gpu3070-generations", required=True,
                    help="analysis/large_run_2026-10-29/generations.csv (the 3070's first 33 generations)")
    ap.add_argument("--check-job", default=None,
                    help="job number of the shared/per_child check behind mutation_csv, for the thesis caption "
                         "(the CSV does not record it; left out of the caption when not given)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run, fac = load_run(a.report), load_factor(a.mutation_csv)
    cpu = load_cpu(a.cpu_report, a.versions_csv)
    tf = load_cpu(a.tinyfat_report)
    g3070 = load_3070(a.gpu3070_generations, run)
    other, meas, est = estimate(run, fac)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"ERROR: {out} exists and is not empty; pick a new folder")
    out.mkdir(parents=True, exist_ok=True)
    H = 3600
    tot_m, tot_e = meas.sum(), est["f"]["total"].sum()
    tot_lo, tot_hi = est["lo"]["total"].sum(), est["hi"]["total"].sum()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(16, 9.5), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], width_ratios=[1, 1.25], hspace=0.42, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    cx, dx = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # (a) per generation, measured, stacked; the per_child estimate as a line
    g = run["gen"]
    ax.bar(g, run["sim"], 0.8, color=SERIES[0], linewidth=0)
    ax.bar(g, run["mut"], 0.8, bottom=run["sim"], color=SERIES[1], linewidth=0)
    ax.bar(g, other, 0.8, bottom=run["sim"] + run["mut"], color=INK2, linewidth=0)
    ax.step(g, est["f"]["total"], where="mid", color=INK, linewidth=1.6)
    ax.set_xlim(-1, len(g))
    ax.set_ylim(0, meas.max() * 1.12)
    ax.legend(handles=[Patch(color=SERIES[0], label="simulation (measured)"),
                       Patch(color=SERIES[1], label="mutation (measured, shared; gen 0: creating the genomes)"),
                       Patch(color=INK2, label="compile warm-up, selection, saving"),
                       Line2D([], [], color=INK, linewidth=1.6, label="generation with per_child mutation (estimate)")],
              fontsize=7.5, frameon=False, labelcolor=INK, loc="upper left", ncol=2)
    _style(ax, "(a) Seconds per generation, all 150 generations", "generation", "seconds")


    # (c) totals, stacked horizontally
    rows = [("A100, shared\n(measured, job 1863413)", run["sim"].sum(), run["mut"].sum(), other.sum()),
            ("A100, per_child\n(estimate)", run["sim"].sum(), est["f"]["mut"].sum(), other.sum())]
    for i, (lab, s, m, o) in enumerate(rows):
        cx.barh(i, s / H, 0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        cx.barh(i, m / H, 0.55, left=s / H, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5)
        cx.barh(i, o / H, 0.55, left=(s + m) / H, color=INK2, edgecolor=SURFACE, linewidth=1.5)
        t = (s + m + o) / H
        cx.text(t + 0.12, i, f"{t:.2f} h" + ("" if i == 0 else f"  (−{100 * (1 - (s + m + o) / tot_m):.0f}%)"),
                va="center", fontsize=8.5, color=INK)
        cx.text(s / H / 2, i, f"simulation {s / H:.2f} h", va="center", ha="center", fontsize=7.5, color=SURFACE)
        cx.text((s + m / 2) / H, i + 0.38, f"mutation {m / H:.2f} h", va="center", ha="center", fontsize=7.5,
                color=INK)
    cx.set_yticks(range(len(rows)))
    cx.set_yticklabels([r[0] for r in rows], fontsize=8)
    cx.invert_yaxis()
    cx.set_xlim(0, tot_m / H * 1.25)
    cx.set_ylim(len(rows) - 0.4, -0.75)
    _style(cx, "(b) Total for 150 generations, A100", "hours", "")

    # (d) every machine and code, log scale: measured A100, estimates for the rest
    ticks = run["run_ticks"].sum()
    ea_pc = (est["f"]["mut"] + other).sum()          # the per_child EA time of the A100 estimate
    sim_h = lambda us: ticks * us * 1e-6 / H         # noqa: E731
    t3070 = ((run["sim"] + run["warm"]).sum() * g3070["ratio"] + (est["f"]["mut"] + run["sel"]).sum()) / H
    totals = [  # (group, label, hours, kind, gpu)
        ("TinyGPU", "A100, shared (measured)", tot_m / H, "measured", True),
        ("TinyGPU", "A100, per_child", tot_e / H, "estimate", True),
        ("uni PC", "RTX 3070, per_child", t3070, "estimate", True),
        ("uni PC", "tensor-CPU code (20 threads)", sim_h(cpu["cpu"]), "estimate", False),
        ("uni PC", "today's scalar code (20 threads)", sim_h(cpu["scalar"]), "estimate", False),
        ("uni PC", "original code (20 threads)", sim_h(cpu["scalar"]) * cpu["orig_factor"], "estimate", False),
        ("TinyFat", "tensor-CPU code (128 threads)", sim_h(tf["cpu"]), "estimate", False),
        ("TinyFat", "today's scalar code (128 threads)", sim_h(tf["scalar"]), "estimate", False),
        ("TinyFat", "original code (128 threads)", sim_h(tf["scalar"]) * cpu["orig_factor"], "estimate", False),
    ]
    draw_machines(dx, totals, tot_e / H)

    fig.suptitle(f"Large config ({run['config']}, n = 50, P 1000, R 300) on the "
                 f"{run['machine'].split(',')[-1].strip()}: 150 generations, and with per_child mutation",
                 x=0.01, y=0.985, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.01, 0.012,
             f"{run['machine']}. Measured: job 1863413, mutation_rng shared, {tot_m / H:.2f} h. Estimate: mutation of "
             f"gens 1-149 × {fac['f']:.3f} (per_child / shared, median of gens {fac['gens'][0]}-{fac['gens'][-1]} of "
             f"job 1878317: {fac['shared_med']:.1f} s → {fac['per_child_med']:.1f} s;\nband of the per_child total: per-generation "
             f"ratios {fac['lo']:.3f}-{fac['hi']:.3f}, {tot_lo / H:.2f}-{tot_hi / H:.2f} h); everything else as measured.\n"
             f"CPU estimates (simulation only): the run's {ticks / 1e9:.3f} × 10⁹ worm-ticks × µs per worm-tick at n = 50 "
             f"(Step 30 CPU baseline, gens 1+): uni PC tensor-CPU {cpu['cpu']:,.0f}, scalar {cpu['scalar']:,.0f}; "
             f"TinyFat (128 threads) tensor-CPU {tf['cpu']:,.0f}, scalar {tf['scalar']:,.0f}. Original = scalar × "
             f"{cpu['orig_factor']:.2f} (uni PC version runs, n = 50: {cpu['orig_s']:.0f} vs {cpu['head_s']:.0f} s/gen; "
             f"not run on TinyFat).\nRTX 3070: the A100's simulation × {g3070['ratio']:.2f} (3070 / A100 seconds over gens "
             f"{g3070['gens'][0]}-{g3070['gens'][1]}, run of 29 Oct, identical run-ticks) + the per_child EA time.\n"
             f"per_child mutates with other random numbers, so its evolution differs from the measured run (run-ticks "
             f"−1 to −2% in gens 1-5); the estimate keeps the measured simulation. Data: large_a100.csv.",
             fontsize=7, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.15)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"large_a100.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # panel (c) on its own (user, 2026-12-05), the same drawing
    fig, dx = plt.subplots(figsize=(10, 5.6), facecolor=SURFACE)
    draw_machines(dx, totals, tot_e / H, title="150 generations of the large config (n = 50, P 1000, R 300): "
                                              "machines and code")
    import textwrap
    fig.text(0.01, 0.012, "\n".join(textwrap.wrap(
             f"A100 shared: measured (job 1863413, {tot_m / H:.2f} h). Everything else estimated: A100 per_child from "
             f"the measured run with per_child mutation times; RTX 3070 = A100 simulation × {g3070['ratio']:.2f} "
             f"(3070 / A100 simulation seconds over generations {g3070['gens'][0]}-{g3070['gens'][1]} of the "
             f"{g3070['gens'][1] + 1} both ran, identical run-ticks; generation 0 left out: it compiles); "
             f"CPUs = the run's {ticks / 1e9:.3f} × 10⁹ worm-ticks × measured µs per worm-tick at n = 50 (simulation "
             f"only); original code = today's scalar × {cpu['orig_factor']:.2f}. Data: totals.csv.", 190)),
             fontsize=7, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.27, right=0.98, top=0.9, bottom=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"c_machines.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    thesis_files = draw_thesis(run, est, other, meas, out,
                               thesis_caption(run, fac, tot_m, tot_e, tot_lo, tot_hi, a.report, a.check_job))

    with open(out / "large_a100.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["generation", "simulation_s", "mutation_shared_s", "other_s", "generation_shared_s",
                    "mutation_per_child_est_s", "generation_per_child_est_s", "run_ticks"])
        for i in range(len(g)):
            w.writerow([g[i], f"{run['sim'][i]:.3f}", f"{run['mut'][i]:.3f}", f"{other[i]:.3f}", f"{meas[i]:.3f}",
                        f"{est['f']['mut'][i]:.3f}", f"{est['f']['total'][i]:.3f}", int(run["run_ticks"][i])])
    print(run["machine"])
    print(f"  measured (shared): {tot_m:.0f} s = {tot_m / H:.2f} h (report wall {run['wall']:.0f} s); "
          f"simulation {run['sim'].sum() / H:.2f} h, mutation {run['mut'].sum() / H:.2f} h")
    print(f"  per_child estimate: factor {fac['f']:.4f} -> mutation {est['f']['mut'].sum() / H:.2f} h, "
          f"total {tot_e / H:.2f} h (band {tot_lo / H:.2f}-{tot_hi / H:.2f} h), "
          f"-{100 * (1 - tot_e / tot_m):.1f}%")
    with open(out / "totals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["machine", "code", "hours", "days", "kind"])
        for grp, lab, h, kind, _ in totals:
            w.writerow([grp, lab, f"{h:.2f}", f"{h / 24:.2f}", kind])
    for grp, lab, h, kind, _ in totals:
        print(f"  {grp:8s} {lab:36s} {h:9.2f} h  ({h / 24:6.1f} days)")
    print(f"written: {out / 'large_a100.png'}, .pdf, large_a100.csv, totals.csv")
    print("thesis figure: " + ", ".join(str(f) for f in thesis_files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
