#!/usr/bin/env python3
"""Tests for tests/dtype_probe.py (plan_evotorch.md, Step 36). CPU, eager, tiny.

  [1] all four variants run; float32 variants first, then float64 (one dtype per
      compiled process); same-width variants share a width; µs per run-tick =
      seconds / run-ticks; the summary ratios are relative to float32; the table CSV
      has a header and one row per variant
  [2] each pass checks the dtype of the simulation state
  controls: float64 encoded as float32 (dtype not passed through) -> refused; a busy
      machine -> refused before anything is written; an existing output folder -> refused

Usage
-----
    python -m tests.test_dtype_probe
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tests.dtype_probe as DP  # noqa: E402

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


def quiet(*_a, **_k):
    pass


def main():
    with tempfile.TemporaryDirectory() as tmp:
        print("[1] the probe end to end (CPU, eager, n = 11, P 4, R 8)")
        out = Path(tmp) / "rep"
        rc = DP.main(["--device", "cpu", "--n", "11", "--population", "4", "--runs", "8", "--repeats", "2",
                      "--no-compile", "--out", str(out)], idle=lambda: {"verdict": "idle"})
        rows = list(csv.DictReader(open(out / "dtype.csv")))
        summ = list(csv.DictReader(open(out / "summary.csv")))
        table = list(csv.reader(open(out / "dtype_table.csv", encoding="utf-8")))
        check("report written, 4 variants x 2 passes", rc == 0 and len(rows) == 8)
        check("float32 variants run before float64",
              [r["variant"] for r in rows][::2] == ["f32_rule", "f32_same", "f64_rule", "f64_same"])
        by = {r["variant"]: r for r in summ}
        check("same-width variants share a width", by["f32_same"]["width"] == by["f64_same"]["width"])
        check("µs per run-tick = seconds / run-ticks",
              all(abs(float(r["us_per_run_tick"]) - 1e6 * float(r["seconds"]) / int(r["run_ticks"]))
                  <= 0.01 * float(r["us_per_run_tick"]) for r in rows))
        check("ratios relative to float32 (float32 rows = 1.0)",
              float(by["f32_rule"]["ratio_us_per_tick"]) == 1.0 and float(by["f32_same"]["ratio_us_per_tick"]) == 1.0
              and abs(float(by["f64_same"]["ratio_us_per_tick"])
                      - float(by["f64_same"]["us_per_run_tick"]) / float(by["f32_same"]["us_per_run_tick"])) < 0.01)
        check("table: header + 4 rows, 6 columns", len(table) == 5 and all(len(r) == 6 for r in table))

        print("[2] dtype check and controls")
        cfg = DP.configs()[11]
        s = DP.Setup("cpu", cfg, 4, 8, compile=False)
        check("a float64 pass runs in float64", raises(lambda: s.run("float64", s.common)) is None)
        s.batch["float64"] = s.batch["float32"]          # control: dtype not passed through
        err = raises(lambda: s.run("float64", s.common), DP.DtypeProbeError)
        check("control: float64 variant evaluated in float32 -> refused", err and "expected torch.float64" in err)
        err = raises(lambda: DP.main(["--device", "cpu", "--n", "11", "--population", "4", "--runs", "8",
                                      "--no-compile", "--out", f"{tmp}/busy"],
                                     idle=lambda: {"verdict": "busy: GPU load up to 97%"}), DP.DtypeProbeError)
        check("control: busy machine -> refused, nothing written", err and not Path(f"{tmp}/busy").exists())
        check("control: existing output folder -> refused",
              raises(lambda: DP.main(["--device", "cpu", "--n", "11", "--population", "4", "--runs", "8",
                                      "--no-compile", "--out", str(out)], idle=lambda: {"verdict": "idle"}),
                     DP.DtypeProbeError))
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
