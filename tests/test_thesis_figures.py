#!/usr/bin/env python3
"""Tests for the thesis figures 4.2 and 4.3 and their shared style (plan_evotorch.md, Step 37).

  [1] thesis_style: versions (name, colour, marker) as in the thesis table; the version
      mapping; 1-2-5 log ticks; plain labels; machine strings say threads, no host names
  [2] Figure 4.2 on synthetic points.csv files: panel (b)'s x = 100 x R; hollow exactly
      where queued; disturbed points refused, or drawn and named in the caption with
      --include-disturbed; no title, no "worm-tick", no "production" in the drawn text
  [3] Figure 4.3 helpers: crossing statements ((a) none, GPU faster everywhere; (b) one,
      interpolated); on the real break-even report if present: x = 300 x P, the
      crossing ~5,220 runs per generation, the caption says (a) does not cross
  controls: an unknown GPU -> refused; the A100 file given as the RTX 3070 file ->
      refused; a missing column -> refused; an existing output folder -> refused

Usage
-----
    python -m tests.test_thesis_figures
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_thesis_breakeven as TB  # noqa: E402
import analysis.plot_thesis_scaling as TSC  # noqa: E402
import analysis.thesis_style as TS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BREAKEVEN_REPORT = ROOT / "data/runtime_reports/2026-11-15_19-58-30_NVIDIA-GeForce-RTX-3070"
M3070 = "12th Gen Intel(R) Core(TM) i7-12700 (20 cores), NVIDIA GeForce RTX 3070 — cip7b2"
MA100 = "AMD EPYC 7662 64-Core Processor (32 cores), NVIDIA A100-SXM4-40GB — tg093"
_RESULTS = []


def check(name, cond):
    _RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def raises(fn, exc=Exception):
    try:
        fn()
        return None
    except exc as e:  # noqa: BLE001
        return str(e) or type(e).__name__


def points_csv(path, machine, backends, disturbed=(), queued=(), drop_column=None):
    cols = list(TSC.NEED)
    if drop_column:
        cols.remove(drop_column)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for be in backends:
            for dim, xs in (("neurons", (11, 20, 50)), ("runs", (25, 100, 400))):
                for i, x in enumerate(xs):
                    med = (10.0 if be == "scalar" else 1.0) * (i + 1)
                    row = dict(machine=machine, dimension=dim, backend=be, x=x,
                               disturbed=str((be, dim, x) in disturbed), us_per_tick_median=med,
                               us_q1=med * 0.9, us_q3=med * 1.1, runs_queued=str((be, dim, x) in queued),
                               reports="r")
                    w.writerow({k: v for k, v in row.items() if k in cols})
            pop = dict(machine=machine, dimension="population", backend=be, x=25, disturbed="False",
                       us_per_tick_median=1, us_q1=1, us_q3=1, runs_queued="False", reports="r")
            w.writerow({k: v for k, v in pop.items() if k in cols})
    return path


def test_style():
    print("[1] thesis_style")
    check("versions: names, colours and markers of the thesis table",
          [(TS.VERSIONS[k][0], TS.VERSIONS[k][1], TS.VERSIONS[k][2]) for k in TS.VERSIONS] ==
          [("Original code", "#8A94A6", None), ("Optimized CPU code", "#2A5DB0", "o"),
           ("Tensor code (CPU)", "#C04F8F", "s"), ("GPU, consumer (RTX 3070)", "#1FA9C9", "^"),
           ("GPU, HPC (A100)", "#E8A33D", "D")])
    check("every line series has its own marker", len({v[2] for k, v in TS.VERSIONS.items() if k != "original"}) == 4)
    check("mapping: scalar -> optimized (original only by commit), cpu -> tensor, cuda by GPU",
          [TS.version_of("scalar", M3070), TS.version_of("scalar", M3070, "8e17e694c7"),
           TS.version_of("cpu", M3070), TS.version_of("cuda", M3070), TS.version_of("cuda", MA100)]
          == ["optimized_cpu", "original", "tensor_cpu", "gpu_consumer", "gpu_hpc"])
    check("control: CUDA on an unknown GPU -> refused",
          raises(lambda: TS.version_of("cuda", "x, NVIDIA RTX 3500"), TS.ThesisStyleError))
    check("1-2-5 ticks: 0.3..60 -> 0.5 1 2 5 10 20 50", TS.log_ticks(0.3, 60) == [0.5, 1, 2, 5, 10, 20, 50])
    check("wide range -> decades only", TS.log_ticks(2000, 6e6) == [10000, 100000, 1000000])
    check("plain labels: 0.5, 2,500, 19,200, 100k, 5.12M; short style 10k on an axis reaching 100k",
          [TS.plain(v) for v in (0.5, 2500, 19200, 1e5, 5.12e6)] == ["0.5", "2,500", "19,200", "100k", "5.12M"]
          and TS.plain(1e4, short=True) == "10k" and TS.plain(1e4) == "10,000")
    check("machine strings: threads, no host names",
          TS.threads(M3070) == "12th Gen Intel(R) Core(TM) i7-12700 (20 threads), NVIDIA GeForce RTX 3070")


def test_scaling(tmp):
    print("[2] Figure 4.2 (synthetic points)")
    c = points_csv(f"{tmp}/c.csv", M3070, ("scalar", "cpu", "cuda"), queued={("cuda", "runs", 400)})
    h = points_csv(f"{tmp}/h.csv", MA100, ("cuda",), disturbed={("cuda", "runs", 400)})
    err = raises(lambda: TSC.main(["--consumer", c, "--hpc", h, "--out", f"{tmp}/o1"]), TSC.ThesisScalingError)
    check("a disturbed point without --include-disturbed -> refused, nothing written",
          err and "disturbed" in err and not Path(f"{tmp}/o1").exists())
    out = Path(tmp) / "o2"
    TSC.main(["--consumer", c, "--hpc", h, "--include-disturbed", "--out", str(out)])
    rows = list(csv.DictReader(open(out / "fig_4_2_scaling.csv")))
    check("files written (png, pdf, caption, csv)",
          all((out / f).exists() for f in ("fig_4_2_scaling.png", "fig_4_2_scaling.pdf",
                                           "fig_4_2_scaling_caption.txt", "fig_4_2_scaling.csv")))
    check("four versions, two dimensions, three points each (population sweep dropped)",
          len(rows) == 4 * 2 * 3 and {r["dimension"] for r in rows} == {"neurons", "runs"})
    check("panel (b): x = 100 x R; panel (a): x = n",
          all(int(r["x_plotted"]) == (100 * int(r["x"]) if r["dimension"] == "runs" else int(r["x"])) for r in rows))
    check("hollow (queued) exactly where the input says",
          [(r["version"], r["dimension"], r["x"]) for r in rows if r["queued"] == "True"]
          == [("GPU, consumer (RTX 3070)", "runs", "400")])
    cap = (out / "fig_4_2_scaling_caption.txt").read_text()
    check("caption: the disturbed A100 point named, as a false alarm; hollow explained; threads",
          "R = 400" in cap and "false alarm" in cap and "Hollow markers" in cap and "(20 threads)" in cap
          and "cip7b2" not in cap)
    check("no 'worm-tick', 'production' or 'cores' in caption or labels",
          not any(w in cap + open(TSC.__file__).read().split('def draw(')[1]
                  for w in ("worm-tick", "production", " cores)")))
    check("control: the A100 file given as the RTX 3070 file -> refused",
          raises(lambda: TSC.main(["--consumer", h, "--hpc", h, "--include-disturbed", "--out", f"{tmp}/o3"]),
                 TSC.ThesisScalingError))
    bad = points_csv(f"{tmp}/bad.csv", M3070, ("scalar", "cpu", "cuda"), drop_column="us_q3")
    check("control: a missing column -> refused",
          raises(lambda: TSC.main(["--consumer", bad, "--hpc", h, "--include-disturbed", "--out", f"{tmp}/o4"]),
                 TSC.ThesisScalingError))
    check("control: an existing output folder -> refused",
          raises(lambda: TSC.main(["--consumer", c, "--hpc", h, "--include-disturbed", "--out", str(out)]),
                 TSC.ThesisScalingError))


def test_breakeven(tmp):
    print("[3] Figure 4.3")
    xs = [600, 1200, 2400, 4800]
    t, found = TB.crossing_text(xs, [3, 3, 3, 3], [2, 2, 2, 2], "(a)")
    check("no crossing, GPU faster everywhere -> said so", not found and "do not cross" in t and "GPU is faster" in t)
    t, found = TB.crossing_text(xs, [1, 1, 4, 8], [2, 2, 2, 2], "(b)")
    check("one crossing, interpolated log-log between 1,200 and 2,400",
          len(found) == 1 and 1200 < found[0] < 2400 and "cross at" in t)
    if not BREAKEVEN_REPORT.exists():
        print("  (break-even report not present: real-data checks skipped)")
        return
    out = Path(tmp) / "be"
    TB.main([str(BREAKEVEN_REPORT), "--out", str(out)])
    rows = list(csv.DictReader(open(out / "fig_4_3_breakeven.csv")))
    cap = (out / "fig_4_3_breakeven_caption.txt").read_text()
    check("x = 300 x P", all(int(r["runs_per_generation"]) == 300 * int(r["P"]) for r in rows))
    check("whole-generation medians as in breakeven.csv (P = 64: 16.92 / 3.245 s)",
          rows[-1]["cpu_whole_gen_s_median"] == "16.9200" and rows[-1]["gpu_whole_gen_s_median"] == "3.2450")
    check("caption: (a) does not cross, (b) crosses at ~5,2xx runs per generation",
          "In (a), the curves do not cross" in cap and "in (b), the curves cross at ≈ 5,2" in cap)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_style()
        test_scaling(tmp)
        test_breakeven(tmp)
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
