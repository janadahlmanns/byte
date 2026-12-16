#!/usr/bin/env python3
"""Tests for analysis/plot_dtype_machines.py (float32 vs float64 across machines).

  [1] a synthetic probe report and run_selected report render; the CSV holds the
      ratios; the order is CPU, consumer GPU, A100
  [2] refusals: an unpaired config, a disturbed run, no input, a non-empty output folder

Usage
-----
    python -m tests.test_plot_dtype_machines
"""

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_dtype_machines as PM  # noqa: E402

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


def probe(d):
    d = Path(d)
    d.mkdir(parents=True)
    (d / "probe.json").write_text(json.dumps(dict(gpu="NVIDIA GeForce RTX 3070", device="cuda", compile=True)))
    with open(d / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "variant", "us_per_run_tick", "disturbance"])
        w.writeheader()
        for v, us in (("f32_rule", 1.0), ("f64_rule", 1.8), ("f32_same", 1.0), ("f64_same", 1.8)):
            w.writerow(dict(n=11, variant=v, us_per_run_tick=us, disturbance=""))
    return d


def runs(d, gpu="NVIDIA A100-SXM4-40GB", device="cuda", only32=False, disturb=""):
    d = Path(d)
    (d / "configs").mkdir(parents=True)
    (d / "system.json").write_text(json.dumps(dict(cpu_model="12th Gen Intel(R) Core(TM) i7-12700",
                                                   gpus=[dict(name=gpu)])))
    rows = []
    for i, (dt, us) in enumerate((("float32", 2.0), ("float64", 3.0))):
        if only32 and dt == "float64":
            continue
        cp = d / "configs" / f"0{i}_x-{dt}.yaml"
        cp.write_text(yaml.safe_dump(dict(brain=dict(n_neurons=50), experiment=dict(
            evaluator=dict(device=device, compile=device != "cpu"), evolutionary_algorithm=dict(num_generations=10)))))
        rows.append(dict(config=f"dtype_large [dtype={dt}]", status="ok", disturbance=disturb if dt == "float64" else "",
                         config_path=f"/elsewhere/{cp.name}", us_per_run_tick_gens_1plus=us))
    with open(d / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d


def main():
    with tempfile.TemporaryDirectory() as tmp:
        print("[1] rendering")
        out = Path(tmp) / "out"
        rc = PM.main(["--probe", str(probe(f"{tmp}/p")), "--runs", str(runs(f"{tmp}/a")),
                      str(runs(f"{tmp}/c", device="cpu")), "--out", str(out)])
        rows = list(csv.DictReader(open(out / "dtype_machines.csv")))
        check("PNG, PDF and CSV written", rc == 0 and (out / "dtype_machines.png").exists()
              and (out / "dtype_machines.pdf").exists())
        check("ratios in the CSV (probe 1.8, A100 1.5)",
              [r["float64_over_float32"] for r in rows if r["device"] == "cuda"] == ["1.800", "1.500"])
        check("order: CPU, RTX 3070, A100", [r["machine"] for r in rows] == ["i7-12700", "RTX 3070", "A100"])
        print("[2] refusals")
        check("unpaired config", raises(lambda: PM.main(["--runs", str(runs(f"{tmp}/u", only32=True)),
                                                         "--out", f"{tmp}/o1"]), PM.DtypeMachinesError))
        check("disturbed run", raises(lambda: PM.main(["--runs", str(runs(f"{tmp}/d", disturb="busy")),
                                                       "--out", f"{tmp}/o2"]), PM.DtypeMachinesError))
        check("no input", raises(lambda: PM.main(["--out", f"{tmp}/o3"]), PM.DtypeMachinesError))
        check("non-empty output folder", raises(lambda: PM.main(["--probe", f"{tmp}/p", "--out", str(out)]),
                                                PM.DtypeMachinesError))
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
