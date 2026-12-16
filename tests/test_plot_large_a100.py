#!/usr/bin/env python3
"""Tests for analysis/plot_large_a100.py (the large config on the A100, per_child and CPU
estimates). Runs on the real reports in data/runtime_reports (skipped with a FAIL line if
they are missing).

  [1] the measured total equals the run's per-generation sums and is within 0.1% of the
      report's wall time; the per_child estimate scales only gens 1+ mutation
  [2] totals.csv: the CPU rows equal worm-ticks x µs per tick; original = scalar x the
      version-run ratio; the 3070 row uses the 3070/A100 ratio
  [3] refusals: an existing non-empty output folder; a mutation CSV without per_child;
      a 3070 file whose run-ticks differ from the A100 run

Usage
-----
    python -m tests.test_plot_large_a100
"""

import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_large_a100 as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "data" / "runtime_reports"
ARGS = dict(report=R / "2026-11-04_22-40-16_NVIDIA-A100-SXM4-40GB_job1863413",
            mutation=ROOT / "analysis/out/large_mutation_a100/mutation_rng.csv",
            cpu=R / "2026-11-16_15-15-23_NVIDIA-GeForce-RTX-3070",
            versions=ROOT / "analysis/out/versions/versions.csv",
            tinyfat=R / "2026-11-16_17-29-45_AMD-EPYC-7502-32-Core-Processor_job1614522",
            g3070=ROOT / "analysis/large_run_2026-10-29/generations.csv")
_RESULTS = []


def check(name, cond):
    _RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def argv(out, **over):
    a = {**ARGS, **over}
    return [str(a["report"]), str(a["mutation"]), "--cpu-report", str(a["cpu"]), "--versions-csv", str(a["versions"]),
            "--tinyfat-report", str(a["tinyfat"]), "--gpu3070-generations", str(a["g3070"]), "--out", str(out)]


def refused(av):
    try:
        P.main(av)
        return None
    except SystemExit as e:
        return str(e)


def main():
    missing = [k for k, p in ARGS.items() if not Path(p).exists()]
    if missing:
        check(f"inputs present (missing: {missing})", False)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        P.main(argv(out))
        run, fac = P.load_run(ARGS["report"]), P.load_factor(ARGS["mutation"])
        rows = list(csv.DictReader(open(out / "large_a100.csv")))
        meas = sum(float(r["generation_shared_s"]) for r in rows)
        print("\n[1] Measured run and per_child estimate")
        check(f"measured total {meas:.0f} s = per-generation sums, within 0.1% of the report's wall {run['wall']:.0f} s",
              abs(meas - (run["sim"] + run["mut"] + run["warm"] + run["sel"]).sum()) < 1
              and abs(meas - run["wall"]) / run["wall"] < 1e-3)
        mut_pc = np.array([float(r["mutation_per_child_est_s"]) for r in rows])
        check(f"per_child: gen 0 kept ({mut_pc[0]:.1f} s), gens 1+ x {fac['f']:.4f}",
              abs(mut_pc[0] - run["mut"][0]) < 1e-3 and np.allclose(mut_pc[1:], run["mut"][1:] * fac["f"], atol=1e-3))
        print("\n[2] totals.csv")
        t = {(r["machine"], r["code"]): float(r["hours"]) for r in csv.DictReader(open(out / "totals.csv"))}
        cpu, tf = P.load_cpu(ARGS["cpu"], ARGS["versions"]), P.load_cpu(ARGS["tinyfat"])
        ticks = run["run_ticks"].sum()
        h = lambda us: ticks * us * 1e-6 / 3600   # noqa: E731
        check("CPU rows = worm-ticks x µs per tick (uni PC and TinyFat)",
              abs(t[("uni PC", "tensor-CPU code (20 threads)")] - h(cpu["cpu"])) < 0.01
              and abs(t[("TinyFat", "today's scalar code (128 threads)")] - h(tf["scalar"])) < 0.01)
        check(f"original = scalar x {cpu['orig_factor']:.3f} on both machines",
              abs(t[("uni PC", "original code (20 threads)")] / t[("uni PC", "today's scalar code (20 threads)")]
                  - cpu["orig_factor"]) < 1e-3
              and abs(t[("TinyFat", "original code (128 threads)")] / t[("TinyFat", "today's scalar code (128 threads)")]
                      - cpu["orig_factor"]) < 1e-3)
        g = P.load_3070(ARGS["g3070"], run)
        check(f"3070 ratio {g['ratio']:.3f} (gens {g['gens'][0]}-{g['gens'][1]}), 3070 row {t[('uni PC', 'RTX 3070, per_child')]:.2f} h",
              1.5 < g["ratio"] < 3 and t[("uni PC", "RTX 3070, per_child")] > t[("TinyGPU", "A100, per_child")])
        print("\n[2b] Thesis figure (panels a and b)")
        cap_path = out / "fig_large_a100_caption.txt"
        check("thesis figure written: png, pdf, caption",
              all((out / f).exists() for f in ("fig_large_a100.png", "fig_large_a100.pdf", cap_path.name)))
        cap = cap_path.read_text()
        tot_e = float(sum(float(r["generation_per_child_est_s"]) for r in rows)) / 3600
        check(f"caption: totals {meas / 3600:.2f} h measured, {tot_e:.2f} h estimated; factor {fac['f']:.3f}",
              f"{meas / 3600:.2f} h" in cap and f"{tot_e:.2f} h" in cap and f"{fac['f']:.3f}" in cap)
        check("caption: thesis terms only (no shared / per_child / worm-tick / cores), threads, the measured job",
              not any(w in cap for w in ("shared", "per_child", "worm", " cores)"))
              and "threads)" in cap and "job 1863413" in cap)
        check("labels: sequential / parallel mutation, no job numbers",
              P.THESIS_SEQ == "sequential mutation (measured)" and P.THESIS_PAR == "parallel mutation (estimate)")
        check("colours: simulation = the A100 version colour, mutation purple, other light grey",
              (P.THESIS_SIM, P.THESIS_MUT, P.THESIS_OTHER) == ("#E8A33D", "#5B3F95", "#BDBDBD")
              and P.THESIS_MUT not in [v[1] for v in __import__("analysis.thesis_style",
                                                                fromlist=["VERSIONS"]).VERSIONS.values()])
        out2 = Path(tmp) / "out2"
        P.main(argv(out2) + ["--check-job", "1878317"])
        check("--check-job names the check's job in the caption; without it, none is named",
              "check: job 1878317" in (out2 / cap_path.name).read_text() and "check: job" not in cap)

        print("\n[3] Refusals")
        e = refused(argv(out))
        check(f"an existing non-empty output folder ({(e or '-')[:50]})", e and "not empty" in e)
        bad = Path(tmp) / "mut.csv"
        with open(ARGS["mutation"]) as f, open(bad, "w") as g_:
            g_.writelines(l for l in f if not l.startswith("per_child"))
        e = refused(argv(Path(tmp) / "o2", mutation=bad))
        check(f"a mutation CSV without per_child ({(e or '-')[:50]})", e and "per_child" in e)
        bad3070 = Path(tmp) / "g3070.csv"
        lines = open(ARGS["g3070"]).read().splitlines()
        hdr = lines[0].split(",")
        k = hdr.index("run_ticks")
        cells = lines[2].split(",")
        cells[k] = str(int(cells[k]) + 1)
        lines[2] = ",".join(cells)
        bad3070.write_text("\n".join(lines) + "\n")
        e = refused(argv(Path(tmp) / "o3", g3070=bad3070))
        check(f"a 3070 file with other run-ticks ({(e or '-')[:50]})", e and "run-ticks differ" in e)
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    for n in failed:
        print(f"  FAILED: {n}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
