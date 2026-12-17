#!/usr/bin/env python3
"""shared vs per_child mutation on one machine (plan Step 27; A100 check 2026-11-16).

Reads a run_selected report with the two `large_mutation_rng` configs
(configs/sweeps/large_mutation_rng.yaml) and draws:

  (a) seconds per EA generation (1+), stacked: simulation (without the compile
      warm-up), mutation (`genomes` in [EA timing]), selection + HDF5; the two modes
      side by side per generation
  (b) the mutation's share of each generation, per mode

Output: mutation_rng.png / .pdf and mutation_rng.csv in --out.

Usage
-----
    python -m analysis.plot_mutation_rng data/runtime_reports/<report> --out analysis/out/large_mutation_a100
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import analysis.plot_scaling as PS
from analysis.plot_neuron_scaling import INK, INK2, SERIES, SURFACE, _style

MODES = ("shared", "per_child")


def load(report):
    report = Path(report)
    machine = PS.machine_of(json.loads((report / "system.json").read_text()))[0]
    status = {r["config"]: r for r in csv.DictReader(open(report / "summary.csv", newline=""))}
    data = {}
    for mode in MODES:
        name = f"large_mutation_rng [mutation_rng={mode}]"
        if name not in status:
            raise SystemExit(f"ERROR: {report.name} has no {name!r}")
        if status[name]["status"] != "ok" or status[name].get("disturbance"):
            raise SystemExit(f"ERROR: {name}: status {status[name]['status']!r}, "
                             f"disturbance {status[name].get('disturbance')!r}")
        rows = [r for r in csv.DictReader(open(report / "generations.csv", newline=""))
                if r["config"] == name and int(r["generation"]) >= 1]
        if not rows or not all(r.get("simulate_s") for r in rows):
            raise SystemExit(f"ERROR: {name}: no generation 1+ timing with warm-up columns")
        data[mode] = dict(gen=[int(r["generation"]) for r in rows],
                          mut=np.array([float(r["genomes_s"]) for r in rows]),
                          sim=np.array([float(r["simulate_s"]) for r in rows]),
                          sel=np.array([float(r["select_save_s"]) for r in rows]),
                          wall=float(status[name]["wall_s"]))
    if data["shared"]["gen"] != data["per_child"]["gen"]:
        raise SystemExit("ERROR: the two modes have different generations")
    return machine, data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    machine, d = load(a.report)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    gens = d["shared"]["gen"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    w, gap = 0.36, 0.04
    for j, mode in enumerate(MODES):
        x = np.arange(len(gens)) + (j - 0.5) * (w + gap)
        m = d[mode]
        ax.bar(x, m["sim"], w, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
        ax.bar(x, m["mut"], w, bottom=m["sim"], color=SERIES[1], edgecolor=SURFACE, linewidth=2)
        ax.bar(x, m["sel"], w, bottom=m["sim"] + m["mut"], color=INK2, edgecolor=SURFACE, linewidth=0.5)
        for xi, tot in zip(x, m["sim"] + m["mut"] + m["sel"]):
            ax.text(xi, tot + 2, f"{tot:.0f} s", ha="center", va="bottom", fontsize=6.5, color=INK)
            ax.text(xi, -6, "shared" if mode == "shared" else "per_child", ha="center", va="top",
                    fontsize=6, color=INK2, rotation=0)
    ax.set_xticks(np.arange(len(gens)))
    ax.set_xticklabels([f"\n\ngeneration {g}" for g in gens], fontsize=7.5)
    ax.set_ylim(bottom=0)
    ax.legend(handles=[Patch(color=SERIES[0], label="simulation (no compile warm-up)"),
                       Patch(color=SERIES[1], label="mutation"),
                       Patch(color=INK2, label="selection + HDF5")],
              fontsize=7.5, frameon=False, labelcolor=INK, loc="upper left", ncol=3)
    ax.set_ylim(0, max((m["sim"] + m["mut"] + m["sel"]).max() for m in d.values()) * 1.18)
    _style(ax, "(a) Seconds per EA generation", "", "seconds")

    med = {}
    for j, mode in enumerate(MODES):
        m = d[mode]
        share = 100 * m["mut"] / (m["sim"] + m["mut"] + m["sel"])
        med[mode] = dict(mut=float(np.median(m["mut"])), gen=float(np.median(m["sim"] + m["mut"] + m["sel"])),
                         share=float(np.median(share)), wall=m["wall"])
        bx.plot(gens, share, color=INK if mode == "shared" else INK2, marker="o" if mode == "shared" else "s",
                markersize=7, linewidth=2)
        bx.text(gens[-1] + 0.15, share[-1], f"{mode}\n{med[mode]['share']:.1f}% (median)", va="center",
                fontsize=7.5, color=INK)
    bx.set_xlim(gens[0] - 0.3, gens[-1] + 1.3)
    bx.set_ylim(0, max(med["shared"]["share"] * 1.3, 5))
    bx.set_xticks(gens)
    _style(bx, "(b) Mutation's share of each generation", "generation", "% of the generation")

    speed = med["shared"]["mut"] / med["per_child"]["mut"]
    faster = 1 - med["per_child"]["gen"] / med["shared"]["gen"]
    fig.suptitle(f"Mutation: shared (serial) vs per_child (parallel) on {machine.split(',')[-1].strip()}",
                 x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.01, 0.005,
             f"{machine}. Large config (n = 50, P 1000, R 300). Medians of generations {gens[0]}-{gens[-1]}: "
             f"mutation {med['shared']['mut']:.1f} s -> {med['per_child']['mut']:.1f} s ({speed:.1f}x), "
             f"generation {med['shared']['gen']:.0f} s -> {med['per_child']['gen']:.0f} s (-{100 * faster:.0f}%). "
             f"Simulation unchanged. Data: mutation_rng.csv.", fontsize=6.5, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"mutation_rng.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    with open(out / "mutation_rng.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["mode", "generation", "simulation_s", "mutation_s", "select_save_s", "generation_s",
                     "mutation_share_pct"])
        for mode in MODES:
            m = d[mode]
            for g, s_, mu, se in zip(m["gen"], m["sim"], m["mut"], m["sel"]):
                wr.writerow([mode, g, f"{s_:.3f}", f"{mu:.3f}", f"{se:.3f}", f"{s_ + mu + se:.3f}",
                             f"{100 * mu / (s_ + mu + se):.2f}"])
    print(f"{machine}")
    for mode in MODES:
        print(f"  {mode:9s} mutation {med[mode]['mut']:6.2f} s, generation {med[mode]['gen']:6.1f} s, "
              f"mutation share {med[mode]['share']:5.2f}%, wall {med[mode]['wall']:.0f} s")
    print(f"written: {out / 'mutation_rng.png'}, .pdf, mutation_rng.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
