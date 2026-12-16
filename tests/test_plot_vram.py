#!/usr/bin/env python3
"""Tests for analysis/plot_vram.py (the VRAM sweep figure), on small synthetic reports.

  [1] the fastest size per n; "all runs fit (not rerun)" rows take the first all-fit time
  [2] the CSV's relative times = seconds / the n's fastest seconds
  [3] refusals: lifespans that differ between widths; a 'not rerun' row without a
      measured all-fit row; an existing non-empty output folder

Usage
-----
    python -m tests.test_plot_vram
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_vram as PV  # noqa: E402

_RESULTS = []
FIELDS = ["mode", "device", "gpu", "n", "factor", "vram_gib", "width", "all_runs", "all_runs_fit", "status",
          "seconds", "us_per_run_tick", "iterations", "run_ticks", "peak_alloc_mib", "peak_reserved_mib",
          "all_runs_need_est_mib", "new_graphs", "lifespans_identical"]


def check(name, cond):
    _RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def report(folder, gpu, rows):
    d = Path(folder)
    d.mkdir(parents=True)
    (d / "nvidia-smi.txt").write_text(f"name, driver_version, memory.total [MiB]\n{gpu}, 1.0, 40960 MiB\n")
    with open(d / "vram.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for n, size, fit, status, sec, same in rows:
            w.writerow({k: "" for k in FIELDS} | dict(n=n, vram_gib=size, all_runs_fit=fit, status=status,
                                                      seconds=sec, lifespans_identical=same))
    return d


def raises(fn):
    try:
        fn()
        return None
    except SystemExit as e:
        return str(e)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        good = [(11, 2.0, False, "ok", 2.0, True), (11, 4.0, True, "ok", 1.5, True),
                (11, 8.0, True, "all runs fit (not rerun)", "", ""),
                (50, 2.0, False, "ok", 30.0, True), (50, 4.0, False, "ok", 25.0, True),
                (50, 8.0, False, "ok", 27.5, True)]
        r1 = report(Path(tmp) / "a", "NVIDIA A100-SXM4-40GB", good)
        d = PV.load(r1)
        print("\n[1] Loading")
        check("fastest size per n: n = 11 at 4 GiB, n = 50 at 4 GiB",
              PV.best(d[11])[:2] == (4.0, 1.5) and PV.best(d[50])[:2] == (4.0, 25.0))
        check("a 'not rerun' row repeats the first all-fit time, marked unmeasured", d[11][2] == (8.0, 1.5, True, False))
        print("\n[2] CSV")
        out = Path(tmp) / "out"
        PV.main([str(r1), "--out", str(out)])
        rows = list(csv.DictReader(open(out / "vram.csv")))
        r50 = {float(r["vram_gib"]): float(r["relative_to_fastest"]) for r in rows if r["n"] == "50"}
        check(f"relative = seconds / fastest ({r50})", abs(r50[2.0] - 1.2) < 1e-4 and abs(r50[8.0] - 1.1) < 1e-4
              and (out / "vram.png").exists())
        print("\n[3] Refusals")
        bad = report(Path(tmp) / "b", "NVIDIA A100-SXM4-40GB", good[:1] + [(11, 4.0, True, "ok", 1.5, False)])
        e = raises(lambda: PV.load(bad))
        check(f"lifespans that differ between widths ({(e or '-')[:40]})", e and "lifespans differ" in e)
        orphan = report(Path(tmp) / "c", "NVIDIA A100-SXM4-40GB", [(11, 2.0, False, "ok", 2.0, True),
                                                                   (11, 4.0, True, "all runs fit (not rerun)", "", "")])
        e = raises(lambda: PV.load(orphan))
        check(f"'not rerun' without a measured all-fit row ({(e or '-')[:40]})", e and "without a measured" in e)
        e = raises(lambda: PV.main([str(r1), "--out", str(out)]))
        check(f"an existing non-empty output folder ({(e or '-')[:40]})", e and "not empty" in e)
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    for n in failed:
        print(f"  FAILED: {n}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
