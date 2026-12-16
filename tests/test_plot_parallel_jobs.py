#!/usr/bin/env python3
"""Tests for analysis/plot_parallel_jobs.py on a small synthetic sacct export.

  [1] parsing: array tasks and the sequential job; Elapsed with days ("1-02:00:00")
  [2] the CSV: t = 0 at the first array task's start, and at the sequential job's own start
  [3] refusals: a missing sequential job; a sequential report longer than the job;
      an existing non-empty output folder

Usage
-----
    python -m tests.test_plot_parallel_jobs
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_parallel_jobs as PJ  # noqa: E402

_RESULTS = []
SACCT = """JobID|Submit|Start|End|Elapsed|NodeList
10_0|2026-01-01T10:00:00|2026-01-01T10:10:00|2026-01-01T10:30:00|00:20:00|n1
10_0.batch|2026-01-01T10:10:00|2026-01-01T10:10:00|2026-01-01T10:30:00|00:20:00|n1
10_1|2026-01-01T10:00:00|2026-01-01T10:05:00|2026-01-01T10:26:00|00:21:00|n2
11|2026-01-01T10:00:10|2026-01-01T10:30:00|2026-01-01T11:12:00|00:42:00|n1
"""


def check(name, cond):
    _RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def summary(folder, walls):
    d = Path(folder)
    d.mkdir(parents=True)
    with open(d / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "status", "wall_s"])
        for i, s in enumerate(walls):
            w.writerow([f"x [simulation_seed={i + 2}]", "ok", s])
    return d


def refused(argv):
    try:
        PJ.main(argv)
        return None
    except SystemExit as e:
        return str(e)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sa = Path(tmp) / "sacct.txt"
        sa.write_text(SACCT)
        print("\n[1] Parsing")
        tasks, seq = PJ.load_sacct(sa, "10", "11")
        check("two array tasks (the .batch step ignored) and the sequential job",
              sorted(tasks) == [0, 1] and seq["elapsed"] == 42 * 60)
        check("Elapsed with days", PJ.seconds("1-02:00:05") == 93605 and PJ.seconds("00:24:41") == 1481)
        print("\n[2] CSV")
        rep = summary(Path(tmp) / "seq", [1200, 1220])
        out = Path(tmp) / "out"
        PJ.main([str(sa), "--array", "10", "--sequential", "11", "--sequential-report", str(rep), "--out", str(out)])
        rows = {r["job"]: r for r in csv.DictReader(open(out / "parallel_jobs.csv"))}
        check("t = 0 at the first task's start: task 1 at 0-21 min, task 0 at 5-25 min",
              float(rows["10_1"]["start_min"]) == 0 and float(rows["10_1"]["end_min"]) == 21
              and float(rows["10_0"]["start_min"]) == 5 and float(rows["10_0"]["end_min"]) == 25)
        check("sequential from its own start: 0-42 min; no queue columns",
              float(rows["11"]["start_min"]) == 0 and float(rows["11"]["end_min"]) == 42
              and "wait_min" not in rows["11"] and (out / "parallel_jobs.png").exists())
        print("\n[3] Refusals")
        e = refused([str(sa), "--array", "10", "--sequential", "99", "--out", str(Path(tmp) / "o2")])
        check(f"a missing sequential job ({(e or '-')[:40]})", e and "no job 99" in e)
        long_rep = summary(Path(tmp) / "long", [2000, 2000])
        e = refused([str(sa), "--array", "10", "--sequential", "11", "--sequential-report", str(long_rep),
                     "--out", str(Path(tmp) / "o3")])
        check(f"a sequential report longer than the job ({(e or '-')[:40]})", e and "longer than" in e)
        e = refused([str(sa), "--array", "10", "--sequential", "11", "--out", str(out)])
        check(f"an existing non-empty output folder ({(e or '-')[:40]})", e and "not empty" in e)
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    for n in failed:
        print(f"  FAILED: {n}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
