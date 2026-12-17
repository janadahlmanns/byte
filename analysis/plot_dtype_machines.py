#!/usr/bin/env python3
"""float32 vs float64 across machines (plan_evotorch.md, Step 36): one bar chart.

Inputs (each optional, at least one):
  --probe REPORT     tests/dtype_probe report (GPU, one generation, same genomes and seeds);
                     its "own width" variants are used
  --runs REPORT ...  run_selected reports of the dtype presets (full EA runs: dtype_cpu,
                     dtype_a100). Pairs are matched by config name ("X [dtype=float32]" /
                     "X [dtype=float64]"); the measure is us_per_run_tick_gens_1plus from
                     summary.csv; n and the device come from the report's expanded configs.

Left: µs per worm-tick, float32 and float64 side by side (log scale). Right: float64 /
float32 per worm-tick. A disturbed run or an unpaired config is refused.

Usage
-----
    python -m analysis.plot_dtype_machines --probe <3070 probe report> \\
        --runs <cpu report> <a100 report> --out analysis/out/<new folder>
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import yaml

from analysis.plot_neuron_scaling import INK, INK2, SERIES, SURFACE, _style

PAIR = re.compile(r"^(.*) \[dtype=(float32|float64)\]$")


class DtypeMachinesError(ValueError):
    pass


def short_machine(system, device):
    if device == "cpu":
        return system.get("cpu_model", "CPU").replace("12th Gen Intel(R) Core(TM) ", "").strip()
    gpus = system.get("gpus") or []
    name = gpus[0]["name"] if gpus else "GPU"
    return name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").replace("-SXM4-40GB", "")


def from_probe(report):
    report = Path(report)
    meta = json.loads((report / "probe.json").read_text())
    rows = {(int(r["n"]), r["variant"]): r for r in csv.DictReader(open(report / "summary.csv", newline=""))}
    out = []
    for n in sorted({n for n, _v in rows}):
        a, b = rows.get((n, "f32_rule")), rows.get((n, "f64_rule"))
        if not (a and b):
            raise DtypeMachinesError(f"{report}: n = {n} lacks f32_rule or f64_rule")
        for r in (a, b):
            if r["disturbance"]:
                raise DtypeMachinesError(f"{report}: {r['variant']} at n = {n} disturbed ({r['disturbance']})")
        out.append(dict(machine=short_machine({"gpus": [{"name": meta["gpu"]}]}, "cuda"), device=meta["device"], n=n,
                        f32=float(a["us_per_run_tick"]), f64=float(b["us_per_run_tick"]),
                        kind="probe: 1 generation", compile=meta.get("compile", True)))
    return out


def from_runs(report):
    report = Path(report)
    system = json.loads((report / "system.json").read_text())
    rows = list(csv.DictReader(open(report / "summary.csv", newline="")))
    pairs = {}
    for r in rows:
        m = PAIR.match(r["config"])
        if not m:
            continue
        if r["status"] != "ok":
            raise DtypeMachinesError(f"{report}: {r['config']} has status {r['status']!r}")
        if r.get("disturbance"):
            raise DtypeMachinesError(f"{report}: {r['config']} disturbed ({r['disturbance']})")
        cfg = yaml.safe_load((report / "configs" / Path(r["config_path"]).name).read_text())
        pairs.setdefault(m.group(1), {})[m.group(2)] = (r, cfg)
    out = []
    for name, p in sorted(pairs.items()):
        if set(p) != {"float32", "float64"}:
            raise DtypeMachinesError(f"{report}: {name} has only {sorted(p)}")
        (r32, c32), (r64, _c64) = p["float32"], p["float64"]
        ev = c32["experiment"]["evaluator"]
        out.append(dict(machine=short_machine(system, ev["device"]), device=ev["device"],
                        n=int(c32["brain"]["n_neurons"]), f32=float(r32["us_per_run_tick_gens_1plus"]),
                        f64=float(r64["us_per_run_tick_gens_1plus"]),
                        kind=f"EA, {c32['experiment']['evolutionary_algorithm']['num_generations']} generations",
                        compile=bool(ev["compile"])))
    if not out:
        raise DtypeMachinesError(f"{report}: no float32/float64 config pair")
    return out


def order(points):
    """CPU first, then the GPUs from the consumer card to the datacenter card."""
    def rank(p):
        if p["device"] == "cpu":
            return 0
        return 2 if "A100" in p["machine"] else 1
    return sorted(points, key=lambda p: (rank(p), p["machine"], p["n"]))


def draw(points, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    labels = [f"{p['machine']}\nn = {p['n']}\n({p['kind']}{'' if p['compile'] else ', eager'})" for p in points]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.35, 1]})
    for i, p in enumerate(points):
        for j, (key, col) in enumerate((("f32", SERIES[0]), ("f64", SERIES[1]))):
            x = i + (j - 0.5) * 0.38
            ax.bar(x, p[key], 0.34, color=col, linewidth=0)
            ax.text(x, p[key] * 1.08, f"{p[key]:.3g}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(min(p["f32"] for p in points) * 0.5, max(p["f64"] for p in points) * 3)
    ax.set_xticks(range(len(points)))
    ax.set_xticklabels(labels, fontsize=7.5)
    _style(ax, "(a) µs per worm-tick", "", "µs per worm-tick (log)")
    ax.legend(handles=[Patch(color=SERIES[0], label="float32"), Patch(color=SERIES[1], label="float64")],
              fontsize=8, frameon=False, labelcolor=INK, loc="upper left")
    ratios = [p["f64"] / p["f32"] for p in points]
    bx.bar(range(len(points)), ratios, 0.55, color=SERIES[1], linewidth=0)
    bx.axhline(1, color=INK2, linewidth=0.8)
    for i, r in enumerate(ratios):
        bx.text(i, r + 0.04, f"×{r:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    bx.set_ylim(0, max(ratios) * 1.25)
    bx.set_xticks(range(len(points)))
    bx.set_xticklabels([f"{p['machine']}\nn = {p['n']}" for p in points], fontsize=8)
    _style(bx, "(b) float64 / float32 (time per worm-tick)", "", "slowdown of float64")
    fig.suptitle("float32 vs float64: CPU, RTX 3070 and A100", x=0.01, ha="left", fontsize=11, color=INK,
                 fontweight="bold")
    fig.text(0.01, 0.01,
             "µs per worm-tick: simulation time divided by the worm-ticks simulated, the fair measure because the two "
             "types round differently and can live slightly different lives. Probe: one generation, the same genomes and "
             "seeds for both types, own width rule, median of 3 passes. EA: full evolutionary runs (per_child), mean of "
             "generations 1+; the float32 and float64 populations can drift apart. CPU: tensor code without compile "
             "(CPU float64 computes tanh with math.tanh for the bit-exact reference, which cannot be compiled).",
             fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    written = []
    for ext in ("png", "pdf"):
        fig.savefig(out / f"dtype_machines.{ext}", dpi=200, facecolor=SURFACE)
        written.append(out / f"dtype_machines.{ext}")
    plt.close(fig)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe", nargs="*", default=[])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not (a.probe or a.runs):
        raise DtypeMachinesError("give at least one --probe or --runs report")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise DtypeMachinesError(f"{out} exists and is not empty; choose a new folder")
    points = order([p for r in a.probe for p in from_probe(r)] + [p for r in a.runs for p in from_runs(r)])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dtype_machines.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "device", "n", "measure", "compile", "us_per_tick_float32", "us_per_tick_float64",
                    "float64_over_float32"])
        for p in points:
            w.writerow([p["machine"], p["device"], p["n"], p["kind"], p["compile"], f"{p['f32']:.3f}",
                        f"{p['f64']:.3f}", f"{p['f64'] / p['f32']:.3f}"])
    written = draw(points, out)
    for p in points:
        print(f"  {p['machine']:12s} n = {p['n']:2d} {p['kind']:22s} float32 {p['f32']:8.3f}  float64 {p['f64']:8.3f}"
              f"  x{p['f64'] / p['f32']:.2f}")
    print("written: " + ", ".join(str(x) for x in written) + f", {out / 'dtype_machines.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DtypeMachinesError as e:
        sys.exit(f"ERROR: {e}")
