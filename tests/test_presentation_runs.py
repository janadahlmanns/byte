#!/usr/bin/env python3
"""Tests for plan_evotorch.md Step 34 (presentation numbers).

  [1] experiment.evaluator.compact_below: absent -> 0.9; 0, 0.9, 1 accepted; -0.1, 1.5,
      "0.9", True refused; an unknown neighbouring key is still refused
  [2] end to end (tiny run_ea, CPU): the value is printed, 0.0 never compacts, the
      default does, and both give identical results (HDF5 datasets equal)
      control: an adapter that ignores the key -> the 0.0 run compacts, and [2] notices
  [3] version_runs.parse_evaluator: today's and the port's log formats, warm-up present
      or absent; a missing evaluator line and an orphan warm-up line are refused
  [4] the job file presentation.yaml builds for every job (the four old commits from
      their own templates); compact_below under `set` instead of `add` is refused
  [5] analysis/plot_presentation on synthetic reports: the numbers in the CSV, the
      pair speed-ups, the compaction identity check, the anchor warning, the refusal of
      a non-empty output folder; disturbed jobs left out by default, kept (and marked)
      with --include-disturbed

Usage
-----
    python -m tests.test_presentation_runs
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analysis.plot_presentation as PP  # noqa: E402
import mvb_torch.adapter as A  # noqa: E402
import tests.version_runs as V  # noqa: E402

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


# ---------------------------------------------------------------------------
# [1] the key
# ---------------------------------------------------------------------------

def test_key():
    print("[1] compact_below: accepted values, refusals")
    check("absent -> 0.9", A.compact_below_of({}) == 0.9)
    check("0, 0.9, 1 accepted", [A.compact_below_of({"compact_below": v}) for v in (0, 0.9, 1)] == [0.0, 0.9, 1.0])
    for bad in (-0.1, 1.5, "0.9", True, None):
        check(f"{bad!r} refused", raises(lambda b=bad: A.compact_below_of({"compact_below": b}), ValueError))
    live = dict(backend="tensor", device="cpu", dtype="float32", philox_rounds=10, compile=False)
    check("validate_evaluator_cfg accepts compact_below",
          raises(lambda: A.validate_evaluator_cfg(dict(live, compact_below=0.5), None)) is None)
    check("a misspelt key is still refused",
          raises(lambda: A.validate_evaluator_cfg(dict(live, compact_belw=0.5), None), KeyError))


# ---------------------------------------------------------------------------
# [2] end to end
# ---------------------------------------------------------------------------

IGNORE_KEY = ("import mvb_torch.adapter as A; A.compact_below_of = lambda cfg: A.COMPACT_BELOW; "
              "import runpy, sys; sys.argv = ['run_ea'] + sys.argv[1:]; "
              "runpy.run_module('simulate.run_ea', run_name='__main__')")


def tiny_run(folder, compact_below, ignore_key=False):
    """A 2-generation lookup EA, 4 genomes x 16 runs, CPU float32 live, eager.
    Returns (stdout, {dataset: array})."""
    import h5py
    cfg = yaml.safe_load((ROOT / "configs/experiments/ea_from_lookup_tensor_cuda.yaml").read_text())
    e = cfg["experiment"]
    e.update(population_size=4, n_runs=16)
    e["evolutionary_algorithm"].update(num_generations=2, elite_size=1)
    e["evaluator"].update(device="cpu", compile=False)
    if compact_below is not None:
        e["evaluator"]["compact_below"] = compact_below
    out = Path(folder)
    out.mkdir(parents=True)
    e["output_folder"] = str(out) + "/"
    (out / "c.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    cmd = ([sys.executable, "-c", IGNORE_KEY] if ignore_key else [sys.executable, "-m", "simulate.run_ea"])
    p = subprocess.run(cmd + ["--config", str(out / "c.yaml")], cwd=ROOT, input="n\n", text=True,
                       capture_output=True, env=dict(os.environ, PYTHONPATH=str(ROOT)), timeout=600)
    if p.returncode:
        raise RuntimeError(p.stdout[-2000:] + p.stderr[-2000:])
    data = {}
    with h5py.File(next(out.glob("*.h5"))) as h:
        h.visititems(lambda n, o: data.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
    return p.stdout, data


def compactions(stdout):
    import re
    return [int(m.group(1)) for m in re.finditer(r"(\d+) compactions", stdout)]


def same_data(a, b):
    import numpy as np
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_end_to_end(tmp):
    print("[2] end to end: printed, passed through, results unchanged")
    out_def, d_def = tiny_run(f"{tmp}/def", None)
    out_off, d_off = tiny_run(f"{tmp}/off", 0.0)
    check("default printed as compact_below=0.9", "compact_below=0.9" in out_def)
    import re
    check("0.0 printed as compact_below=0", re.search(r"compact_below=0(\s|$)", out_off, re.M))
    c_def, c_off = compactions(out_def), compactions(out_off)
    check(f"default compacts ({c_def}), 0.0 never ({c_off})", sum(c_def) > 0 and c_off and sum(c_off) == 0)
    check("identical results (every HDF5 dataset)", same_data(d_def, d_off))
    # control: the key ignored -> the 0.0 run compacts, which the check above would catch
    out_ctl, _ = tiny_run(f"{tmp}/ctl", 0.0, ignore_key=True)
    check("control: an adapter ignoring the key is noticed (the 0.0 run compacts)",
          sum(compactions(out_ctl)) > 0)


# ---------------------------------------------------------------------------
# [3] parser
# ---------------------------------------------------------------------------

HEAD_FMT = ("[tensor-evaluator] 260 genomes x 300 runs in {s}s (856 iterations, 7 ms/iteration, slot "
            "utilisation 94%, longest run 855 ticks, {c} compactions, width 78000 -> 2; width: all runs; "
            "est. 3.8 GB of a 5.6 GB budget)")
PORT_FMT = ("[tensor-evaluator] 260 genomes x 300 runs in {s}s (832 iterations, 28 ms/iteration, slot "
            "utilisation 95%, longest run 831 ticks, {c} compactions, width 56940 -> 1; width: memory cap: a")
WARM = "[tensor-evaluator] compile: warm-up {w} s, 0 new graph(s)"


def log(fmt, n=5, warm=True, drop=None):
    lines, t = [], 0.0
    for g in range(n):
        if g == drop:
            continue
        lines.append((t, fmt.format(s=f"{1 + g:.2f}", c=10 + g)))
        if warm:
            lines.append((t, WARM.format(w=f"0.{g}0")))
        t += 1
    return lines


def test_parser():
    print("[3] parse_evaluator")
    r = V.parse_evaluator(log(HEAD_FMT), 5, [2, 3, 4])
    check("today's format: sim seconds of generations 2-4", r["sim_s"] == [3.0, 4.0, 5.0])
    check("today's format: utilisation, compactions, widths",
          r["utilisation_pct"] == [94] * 3 and r["compactions"] == [12, 13, 14]
          and r["width_start"] == [78000] * 3 and r["width_end"] == [2] * 3)
    check("today's format: warm-up per generation", r["warmup_s"] == [0.2, 0.3, 0.4])
    r = V.parse_evaluator(log(PORT_FMT, warm=False), 5, [2, 3, 4])
    check("the port's format: parsed, warm-up absent -> None",
          r["sim_s"] == [3.0, 4.0, 5.0] and r["width_start"] == [56940] * 3 and r["warmup_s"] == [None] * 3)
    check("a missing evaluator line is refused",
          raises(lambda: V.parse_evaluator(log(HEAD_FMT, drop=3), 5, [2, 3, 4]), V.VersionRunError))
    orphan = [(0.0, WARM.format(w="0.1"))] + log(HEAD_FMT)
    check("a warm-up line before any evaluator line is refused",
          raises(lambda: V.parse_evaluator(orphan, 5, [2, 3, 4]), V.VersionRunError))


# ---------------------------------------------------------------------------
# [4] job file
# ---------------------------------------------------------------------------

def test_jobfile(tmp):
    print("[4] presentation.yaml")
    jf = ROOT / "configs/version_runs/presentation.yaml"
    run = V.plan(jf, Path(tmp) / "plan", Path(tmp) / "wt_unused")
    diffs = json.loads((Path(tmp) / "plan" / "config_diffs.json").read_text())
    names = [j["name"] for j in run["jobs"]]
    check(f"all {len(names)} jobs build", len(names) == 10 and set(diffs) == set(names))
    cfgs = {n: yaml.safe_load((Path(tmp) / "plan" / "configs" / f"{n}.yaml").read_text()) for n in names}
    check("compaction off jobs carry compact_below 0.0, the others none",
          all((cfgs[n]["experiment"]["evaluator"].get("compact_below") == 0.0) == n.startswith("compact_off")
              for n in names))
    check("compile off jobs carry compile false, the others true",
          all(cfgs[n]["experiment"]["evaluator"]["compile"] == (not n.startswith("compile_off")) for n in names))
    n50 = [n for n in names if n.endswith("_n50")]
    check("n = 50 jobs: n_neurons 50, P 260, R 100",
          all(cfgs[n]["brain"]["n_neurons"] == 50 and cfgs[n]["experiment"]["population_size"] == 260
              and cfgs[n]["experiment"]["n_runs"] == 100 for n in n50))
    jobs = yaml.safe_load(jf.read_text())["jobs"]
    bad = copy.deepcopy(jobs)
    j = next(j for j in bad if j["name"] == "compact_off_n11")
    j["set"].update(j.pop("add"))
    bf = Path(tmp) / "bad.yaml"
    bf.write_text(yaml.safe_dump(dict(description="x", jobs=bad)))
    check("compact_below under `set` is refused (the template lacks the key)",
          raises(lambda: V.plan(bf, Path(tmp) / "plan_bad", Path(tmp) / "wt_unused"), V.VersionRunError))


# ---------------------------------------------------------------------------
# [5] plot
# ---------------------------------------------------------------------------

def fake_report(folder, jobs, system):
    d = Path(folder)
    (d / "jobs").mkdir(parents=True)
    (d / "system.json").write_text(json.dumps(system))
    run = dict(jobs=[dict(name=n, sha=f"{i:040x}") for i, n in enumerate(jobs)])
    (d / "run.json").write_text(json.dumps(run))
    for n, r in jobs.items():
        (d / "jobs" / f"{n}.json").write_text(json.dumps(dict(name=n, **r)))
    return d


def job(group, label, backend, secs, sim=None, mean=50.0, util=94, comp=50, width=78000):
    r = dict(group=group, label=label, backend=backend, P=260, status="ok", disturbance="", wall_s=sum(secs),
             seconds=secs, gen=[2, 3, 4], mean_lifespan=[mean] * 3, final=dict(max=1, median=1, mean=mean))
    if sim is not None:
        r["evaluator"] = dict(sim_s=sim, iterations=[1] * 3, utilisation_pct=[util] * 3,
                              compactions=[comp] * 3, width_start=[width] * 3, width_end=[2] * 3,
                              warmup_s=[None] * 3)
    return r


def test_plot(tmp):
    print("[5] plot_presentation")
    system = json.loads(next((ROOT / "data/runtime_reports").glob("*_versions_waterfall_a/system.json")).read_text()) \
        if list((ROOT / "data/runtime_reports").glob("*_versions_waterfall_a/system.json")) else \
        dict(gpu=dict(name="NVIDIA GeForce RTX 3070"))
    wf = {"wfA_0": job("waterfall_a", "original", "scalar", [100, 100, 100]),
          "wfA_1": job("waterfall_a", "port", "cuda", [10, 10, 10]),
          "wfA_7_HEAD": job("waterfall_a", "today", "cuda", [5, 5, 5])}
    pres = {"anchor_n11": job("anchor", "a", "cuda", [5.2] * 3, [5.0, 5.1, 5.2], mean=70.0),
            "compact_off_n11": job("compaction_n11", "b", "cuda", [20] * 3, [19.0, 20.0, 21.0], mean=70.0,
                                   util=40, comp=0),
            "compact_on_n50": job("compaction_n50", "c", "cuda", [40] * 3, [38.0, 39.0, 40.0], mean=20.0),
            "compact_off_n50": job("compaction_n50", "d", "cuda", [45] * 3, [44.0, 44.0, 44.0], mean=20.0,
                                   util=80, comp=0),
            "compile_off_n11": job("compile_n11", "e", "cuda", [15] * 3, [15.0, 15.0, 15.0]),
            "compile_off_n50": job("compile_n50", "f", "cuda", [117] * 3, [117.0, 117.0, 117.0]),
            "mod_dense_n50": job("modulation_n50", "g", "cuda", [130] * 3, [100.0, 100.0, 100.0], width=3345),
            "mod_padded_n50": job("modulation_n50", "h", "cuda", [80] * 3, [50.0, 50.0, 50.0], width=6121),
            "mod_compact_n50": job("modulation_n50", "i", "cuda", [75] * 3, [45.0, 45.0, 45.0], width=6600),
            "mod_compact_stable_n50": job("modulation_n50", "j", "cuda", [70] * 3, [40.0, 40.0, 40.0],
                                          width=8910)}
    w = fake_report(f"{tmp}/wf", wf, system)
    p = fake_report(f"{tmp}/pres", pres, system)
    out = Path(tmp) / "out"
    rc = PP.main([str(p), "--waterfall", str(w), "--out", str(out)])
    import csv
    rows = list(csv.DictReader(open(out / "presentation.csv")))
    by = {(r["job"], r["panel"]): r for r in rows}
    check("figures written", rc == 0 and all((out / f).exists() for f in
          ("presentation.png", "presentation.pdf", "a_waterfall.png", "b_compaction.png", "c_compile.png",
           "d_modulation.png")))
    r = lambda backend, commit="0" * 10: dict(backend=backend, commit=commit, job="x")  # noqa: E731
    check("version colours: original commit grey, other scalar blue, CUDA on the 3070 cyan, on the A100 orange",
          [PP.VERSION_COLOURS[PP.version_of(*a)][1] for a in
           ((r("scalar", "8e17e694c7"), "RTX 3070"), (r("scalar"), "RTX 3070"), (r("cpu"), "x"),
            (r("cuda"), "NVIDIA GeForce RTX 3070"), (r("cuda"), "NVIDIA A100-SXM4-40GB"))]
          == ["#8A94A6", "#2A5DB0", "#C04F8F", "#1FA9C9", "#E8A33D"])
    check("control: CUDA on an unknown GPU has no version colour -> refused",
          raises(lambda: PP.version_of(r("cuda"), "NVIDIA RTX 3500"), PP.PresentationPlotError))
    check("old labels mapped to the thesis terms (no plan step numbers)",
          PP.WATERFALL_LABELS == {"arctanh threshold": "arctanh threshold + modulation loop",
                                  "fast mutation (and Steps 8-20)": "later changes (incl. fast mutation)",
                                  "per_child mutation": "parallel mutation", "today": "final code"}
          and not any("Step" in v for v in PP.WATERFALL_LABELS.values()))
    check("thesis waterfall and its caption written; the caption names machine, runs and generations",
          all((out / f).exists() for f in ("waterfall_thesis.png", "waterfall_thesis.pdf",
                                           "waterfall_thesis_caption.txt"))
          and all(k in (out / "waterfall_thesis_caption.txt").read_text()
                  for k in ("RTX 3070", "One run per commit", "5 generations", "generations 2-4")))
    check("(a) waterfall: medians and speed-up vs original",
          float(by[("wfA_7_HEAD", "a_waterfall")]["gen_median_s"]) == 5.0
          and float(by[("wfA_7_HEAD", "a_waterfall")]["speedup"]) == 20.0)
    check("(b) n = 11: on 5.1 s, off 20 s -> on is x3.92 faster",
          float(by[("anchor_n11", "b_compaction")]["sim_median_s"]) == 5.1
          and abs(float(by[("compact_off_n11", "b_compaction")]["speedup"]) - 20 / 5.1) < 1e-3)
    check("(b) mechanism columns: utilisation and compactions",
          by[("compact_off_n11", "b_compaction")]["utilisation_pct"] == "40"
          and by[("compact_off_n11", "b_compaction")]["compactions"] == "0")
    check("(c) n = 50: compile on 39 s, off 117 s -> x3.0",
          abs(float(by[("compile_off_n50", "c_compile")]["speedup"]) - 3.0) < 1e-9)
    check("(d) modulation: speed-up vs dense and width",
          float(by[("mod_compact_stable_n50", "d_modulation")]["speedup"]) == 2.5
          and by[("mod_compact_stable_n50", "d_modulation")]["width_start"] == "8910")
    check("a non-empty output folder is refused",
          raises(lambda: PP.main([str(p), "--waterfall", str(w), "--out", str(out)]), PP.PresentationPlotError))
    bad = copy.deepcopy(pres)
    bad["compact_off_n50"]["final"]["mean"] = 21.0
    pb = fake_report(f"{tmp}/pres_bad", bad, system)
    check("compaction changing results is refused",
          raises(lambda: PP.main([str(pb), "--waterfall", str(w), "--out", f"{tmp}/out_bad"]),
                 PP.PresentationPlotError))
    slow = copy.deepcopy(pres)
    slow["anchor_n11"]["seconds"] = [6.0] * 3
    ps = fake_report(f"{tmp}/pres_slow", slow, system)
    machine, jobs = PP.load(ps, w)
    ratio, _txt = PP.anchor_check(jobs)
    check("anchor 20% slower than the waterfall -> warning", abs(ratio - 1.2) < 1e-9 and ratio - 1 > PP.ANCHOR_TOLERANCE)
    dist = copy.deepcopy(pres)
    dist["mod_dense_n50"]["disturbance"] = "during: other processes used 4.69 cores on average"
    pd = fake_report(f"{tmp}/pres_dist", dist, system)
    PP.main([str(pd), "--waterfall", str(w), "--out", f"{tmp}/out_dist0"])
    r0 = {r["job"]: r for r in csv.DictReader(open(f"{tmp}/out_dist0/presentation.csv"))}
    check("a disturbed job is left out by default", r0["mod_dense_n50"]["sim_median_s"] == "")
    PP.main([str(pd), "--waterfall", str(w), "--out", f"{tmp}/out_dist1", "--include-disturbed"])
    r1 = {r["job"]: r for r in csv.DictReader(open(f"{tmp}/out_dist1/presentation.csv"))}
    check("--include-disturbed keeps it, with its disturbance in the CSV",
          float(r1["mod_dense_n50"]["sim_median_s"]) == 100.0
          and "4.69 cores" in r1["mod_dense_n50"]["disturbance"]
          and r1["mod_padded_n50"]["disturbance"] == "")
    check("without --refill: no panel (e)", not (out / "e_refill.png").exists()
          and not any(r["panel"] == "e_refill" for r in rows))
    rf = Path(tmp) / "refill"
    rf.mkdir()
    (rf / "probe.json").write_text(json.dumps(dict(n=50, P=260, R=100, width=8949, device="cuda", code="abc")))
    with open(rf / "refill.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "schedule", "compact_below", "repeat", "seconds", "utilisation_pct",
                    "compactions", "waves", "width", "disturbance"])
        for v, sch, cb, secs, wv in (("A", "queue", 0.9, (30, 29, 31), 1), ("B", "queue", 0.0, (55, 54, 56), 1),
                                     ("C", "waves", 0.9, (45, 44, 46), 3), ("D", "waves", 0.0, (70, 69, 71), 3)):
            for k, t in enumerate(secs):
                w.writerow([v, sch, cb, k + 1, t, 90, 5, wv, 8949 if sch == "queue" else 8900,
                            "during: python 3 cores" if v == "D" else ""])
    PP.main([str(p), "--waterfall", str(Path(tmp) / "wf"), "--refill", str(rf), "--out", f"{tmp}/out_refill"])
    re_ = {r["job"]: r for r in csv.DictReader(open(f"{tmp}/out_refill/presentation.csv"))}
    check("--refill: e_refill.png written, A-D medians in the CSV",
          Path(f"{tmp}/out_refill/e_refill.png").exists()
          and [float(re_[f"refill_{v}"]["sim_median_s"] or "nan") for v in "ABC"] == [30.0, 55.0, 45.0])
    check("--refill: speed-up vs today (A): waves with compaction x1.5, 3 waves",
          abs(float(re_["refill_C"]["speedup"]) - 1.5) < 1e-9 and re_["refill_C"]["waves"] == "3")
    check("--refill: a disturbed variant (D) is left out by default", re_["refill_D"]["sim_median_s"] == "")



def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_key()
        test_end_to_end(tmp)
        test_parser()
        test_jobfile(tmp)
        test_plot(tmp)
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
