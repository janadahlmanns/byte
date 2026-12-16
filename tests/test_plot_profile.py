#!/usr/bin/env python3
"""Tests for analysis/plot_profile.py (the original code's profile table).

  [1] a synthetic speedscope file: shares of the worker base, nesting, samples outside
      run_variant_worker ignored, sample weights used
  [2] refusals: no Connection.update frame on line 123 (not the original code); no
      samples inside run_variant_worker; a non-empty output folder
  [3] the July profile (profile.json in the repo root, if present): decide 79.0%, the
      modulation sum 22.7% -- the numbers worked out by hand on 2026-12-03

Usage
-----
    python -m tests.test_plot_profile
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis.plot_profile as PP  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DM = "/x/byte/mvb/brains/decisionmaking_plasticity.py"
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


FRAMES = [dict(name="run_variant_worker", file="/x/byte/mvb/simulation_API.py", line=403),   # 0
          dict(name="simulate_run", file="/x/byte/mvb/simulation_API.py", line=65),          # 1
          dict(name="decide", file=DM, line=468),                                             # 2
          dict(name="update", file=DM, line=123),                                             # 3 modulation sum
          dict(name="update", file=DM, line=125),                                             # 4 tanh
          dict(name="update", file=DM, line=66),                                              # 5 neuron update
          dict(name="propagate", file=DM, line=92),                                           # 6
          dict(name="wait", file="/py/threading.py", line=369),                               # 7
          dict(name="step", file="/x/byte/mvb/world.py", line=40)]                            # 8


def speedscope(path, samples, weights, frames=FRAMES):
    Path(path).write_text(json.dumps(dict(shared=dict(frames=frames), profiles=[
        dict(name="Process 1 Thread 0", samples=samples, weights=weights)])))
    return path


def test_synthetic(tmp):
    print("[1] synthetic profile")
    p = speedscope(f"{tmp}/a.json",
                   [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5, 6], [0, 1, 8], [7]],
                   [4.0, 2.0, 3.0, 1.0, 50.0])
    sh, base, procs = PP.shares(p)
    check("base = samples inside run_variant_worker (10 s; 50 s of waiting ignored)", base == 10.0 and procs == 1)
    check("simulate_run 100%, decide 90%", sh["Simulating worms (simulate_run)"] == 1.0
          and abs(sh["Decision loop (decide)"] - 0.9) < 1e-12)
    check("modulation sum 40%, its tanh 20%, plasticity 60%",
          abs(sh["Modulation sum (sum over modulators)"] - 0.4) < 1e-12
          and abs(sh["np.tanh of the modulation sum"] - 0.2) < 1e-12
          and abs(sh["Plasticity (Connection.update)"] - 0.6) < 1e-12)
    check("neuron update 30% containing propagate 30%",
          abs(sh["Neuron update (input sum + threshold)"] - 0.3) < 1e-12
          and abs(sh["Connection.propagate (w x activity x reliability)"] - 0.3) < 1e-12)
    check("world 10%", abs(sh["World, senses, feeding"] - 0.1) < 1e-12)
    # The checkout's folder name must not matter (a worktree "byte_wt_original" was missed).
    for root in ("/x/byte_wt_original/", "/x/some where/"):
        moved = [dict(f, file=f["file"].replace("/x/byte/", root)) for f in FRAMES]
        p = speedscope(f"{tmp}/{root.strip('/').replace('/', '_')}.json",
                       [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5, 6], [0, 1, 8], [7]],
                       [4.0, 2.0, 3.0, 1.0, 50.0], moved)
        check(f"checkout at {root!r}: same shares", PP.shares(p)[0] == sh)


def test_refusals(tmp):
    print("[2] refusals")
    moved = [dict(f, line=130) if f["line"] == 123 else f for f in FRAMES]
    p = speedscope(f"{tmp}/moved.json", [[0, 1, 2, 3]], [1.0], moved)
    check("no frame at line 123 -> not the original code, refused",
          raises(lambda: PP.shares(p), PP.ProfileTableError))
    p = speedscope(f"{tmp}/main.json", [[7], [3]], [1.0, 1.0])
    check("no samples in run_variant_worker -> refused", raises(lambda: PP.shares(p), PP.ProfileTableError))
    ok = speedscope(f"{tmp}/ok.json", [[0, 1, 2, 3]], [1.0])
    out = Path(tmp) / "out"
    PP.main([f"x={ok}", "--out", str(out)])
    check("table written", (out / "profile_original.png").exists() and (out / "profile_original.csv").exists())
    check("a non-empty output folder is refused",
          raises(lambda: PP.main([f"x={ok}", "--out", str(out)]), PP.ProfileTableError))
    PP.main([f"x={ok}", "--out", f"{tmp}/hl", "--highlight", "Modulation sum (sum over modulators)",
             "np.tanh of the modulation sum"])
    check("--highlight with two table rows: written", (Path(tmp) / "hl" / "profile_original.png").exists())
    check("--highlight with a label that is not a table row is refused, nothing written",
          raises(lambda: PP.main([f"x={ok}", "--out", f"{tmp}/hl2", "--highlight", "Modulation sum"]),
                 PP.ProfileTableError) and not (Path(tmp) / "hl2").exists())


def test_july():
    print("[3] the July profile")
    f = ROOT / "profile.json"
    if not f.exists():
        print("  (profile.json not present: skipped)")
        return
    sh, base, _p = PP.shares(f)
    check(f"decide {100 * sh['Decision loop (decide)']:.1f}% (79.0%), modulation sum "
          f"{100 * sh['Modulation sum (sum over modulators)']:.1f}% (22.7%)",
          round(100 * sh["Decision loop (decide)"], 1) == 79.0
          and round(100 * sh["Modulation sum (sum over modulators)"], 1) == 22.7)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_synthetic(tmp)
        test_refusals(tmp)
        test_july()
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
