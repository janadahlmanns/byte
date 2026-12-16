#!/usr/bin/env python3
"""Tests for analysis/plot_table.py (plain slide tables).

  [1] a CSV with a header renders to a PNG; bold rows and right-aligned columns accepted
  [2] refusals: ragged rows, header only, bold row / column out of range, an existing
      output file

Usage
-----
    python -m tests.test_plot_table
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_table as PT  # noqa: E402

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


def main():
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "ok.csv").write_text("A,Size,GPUs\nx,1 × 2,RTX = A100\ny,3,z\n", encoding="utf-8")
        print("[1] rendering")
        PT.main([str(t / "ok.csv"), "--out", str(t / "a" / "t.png"), "--bold-rows", "1", "--right", "1",
                 "--note", "Source: test."])
        check("PNG written", (t / "a" / "t.png").stat().st_size > 1000)
        print("[2] refusals")
        (t / "ragged.csv").write_text("A,B\n1,2,3\n")
        check("ragged rows", raises(lambda: PT.read(t / "ragged.csv"), PT.TableError))
        (t / "head.csv").write_text("A,B\n")
        check("header only", raises(lambda: PT.read(t / "head.csv"), PT.TableError))
        check("bold row out of range", raises(lambda: PT.main([str(t / "ok.csv"), "--out", str(t / "b.png"),
                                                               "--bold-rows", "5"]), PT.TableError))
        check("column out of range", raises(lambda: PT.main([str(t / "ok.csv"), "--out", str(t / "c.png"),
                                                             "--right", "3"]), PT.TableError))
        check("existing output file", raises(lambda: PT.main([str(t / "ok.csv"), "--out", str(t / "a" / "t.png")]),
                                             PT.TableError))
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
