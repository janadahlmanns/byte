#!/usr/bin/env python3
"""Tests for analysis/plot_dtype.py (the float32/float64 bar chart).

  [1] a synthetic probe report renders (PNG + PDF)
  [2] refusals: a disturbed variant, a missing variant, a non-empty output folder

Usage
-----
    python -m tests.test_plot_dtype
"""

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_dtype as PD  # noqa: E402

FIELDS = ["n", "variant", "dtype", "width", "seconds", "run_ticks", "us_per_run_tick", "disturbance",
          "ratio_us_per_tick", "ratio_seconds"]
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


def report(d, drop=None, disturb=None):
    d = Path(d)
    d.mkdir(parents=True)
    rows = []
    for n, base in ((11, 1.0), (50, 40.0)):
        for v, f in (("f32_rule", 1.0), ("f32_same", 1.0), ("f64_rule", 1.8), ("f64_same", 1.8)):
            if (n, v) == drop:
                continue
            rows.append(dict(n=n, variant=v, dtype="float32" if v.startswith("f32") else "float64", width=1000,
                             seconds=base * f, run_ticks=1000, us_per_run_tick=base * f,
                             disturbance="busy" if (n, v) == disturb else "", ratio_us_per_tick=f, ratio_seconds=f))
    with open(d / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (d / "probe.json").write_text(json.dumps(dict(gpu="Test GPU", repeats=3, compile=True, code="abc",
        points={"11": dict(P=260, R=300, lifespans_agree=1.0), "50": dict(P=260, R=100, lifespans_agree=0.9)})))
    return d


def main():
    with tempfile.TemporaryDirectory() as tmp:
        print("[1] rendering")
        rc = PD.main([str(report(f"{tmp}/ok")), "--out", f"{tmp}/out"])
        check("PNG and PDF written", rc == 0 and Path(f"{tmp}/out/dtype.png").exists()
              and Path(f"{tmp}/out/dtype.pdf").exists())
        print("[2] refusals")
        check("disturbed variant", raises(lambda: PD.main([str(report(f"{tmp}/d", disturb=(50, "f64_rule"))),
                                                           "--out", f"{tmp}/o2"]), PD.DtypePlotError))
        check("missing variant", raises(lambda: PD.main([str(report(f"{tmp}/m", drop=(11, "f64_same"))),
                                                         "--out", f"{tmp}/o3"]), PD.DtypePlotError))
        check("non-empty output folder", raises(lambda: PD.main([f"{tmp}/ok", "--out", f"{tmp}/out"]),
                                                PD.DtypePlotError))
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
