#!/usr/bin/env python3
"""float32 vs float64 on one device (plan_evotorch.md, Step 36).

One generation per brain size, evaluated with `eval_generation_batch` (compile on, live
Philox, the device's contraction), the same genomes and seeds for both dtypes. Four
variants per n:

  f32_rule   float32 at its own width rule (today's production)
  f64_rule   float64 at its own width rule (float64 doubles the slot memory, so fewer
             runs may fit at once)
  f32_same   float32 at the common width (the smaller of the two rule widths)
  f64_same   float64 at the common width -- with f32_same this isolates the arithmetic
             cost from the width

Per variant: one untimed pass (compiles), then --repeats timed passes. The fair measure
is microseconds per run-tick: the dtypes round differently, so lifespans (the work) can
differ slightly. How many lifespans agree between the dtypes is reported, not asserted.
The probe refuses to start on a busy machine and marks a variant during which other
processes ran.

Output (data/runtime_reports/<time>_<gpu>_dtype/): dtype.csv (every pass), summary.csv
(median per n and variant), dtype_table.csv (for analysis/plot_table.py), probe.json,
system.json.

Usage
-----
    python -m tests.dtype_probe                                   # n = 11 and 50 on cuda
    python -m tests.dtype_probe --device cpu --n 11 --population 4 --runs 8 --repeats 1 --no-compile
"""

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mvb_torch.generation as G  # noqa: E402
import simulate.machine_load as ML  # noqa: E402
import simulate.run_selected as RS  # noqa: E402
from mvb.genome.generate_genome_mutate_simple import generate_genome_mutate_simple  # noqa: E402
from mvb.genome.generate_genome_random import generate_random_genome  # noqa: E402
from mvb_torch.compile_cache import use_versioned_compile_cache  # noqa: E402
from mvb_torch.decision import build_output_spec  # noqa: E402
from mvb_torch.genome_codec import encode_genomes, sparse_slot_bytes  # noqa: E402
from tests.devices import sync  # noqa: E402
from tests.width_probe import SWEEPS, memory, reset_memory  # noqa: E402

DTYPES = {"float32": torch.float32, "float64": torch.float64}
# Grouped by dtype: a process uses one dtype in production, and switching dtype within
# one compiled process hits the recompile limit (plan Step 13c fails loudly there), so the
# compiler's graphs are reset once when the dtype changes (reset_compiler).
VARIANTS = (("f32_rule", "float32", "rule"), ("f32_same", "float32", "same"),
            ("f64_rule", "float64", "rule"), ("f64_same", "float64", "same"))
LABELS = {"f32_rule": "float32, own width (production)", "f32_same": "float32, common width",
          "f64_rule": "float64, own width", "f64_same": "float64, common width"}
SIZES = {11: (260, 300), 50: (260, 100)}          # n -> (P, R), as in Steps 34-35
PASS_FIELDS = ["n", "P", "R", "variant", "dtype", "width", "repeat", "seconds", "run_ticks",
               "us_per_run_tick", "iterations", "peak_alloc_mib", "new_graphs", "disturbance"]


class DtypeProbeError(RuntimeError):
    pass


def configs():
    points = {}
    for sw in SWEEPS:
        for _, cfg in RS.expand_sweep(sw):
            points.setdefault(cfg["brain"]["n_neurons"], cfg)
    return points


class Setup:
    """One n: the genomes (as tests/width_probe builds them), the seeds, one encoded
    batch per dtype, and each dtype's width-rule width."""

    def __init__(self, dev, cfg, P, R, compile=True):
        x = cfg["experiment"]
        x["population_size"], x["n_runs"] = P, R
        self.cfg, self.dev, self.P, self.R, self.compile = cfg, dev, P, R, compile
        self.n = int(cfg["brain"]["n_neurons"])
        self.contraction = G.live_contraction(dev)
        rng = np.random.default_rng(5)
        genomes = []
        for i in range(P):
            g = generate_random_genome(cfg, rng_seed=i)
            for _ in range(i % 4):
                g = generate_genome_mutate_simple(g, 0.1, 0.2, rng)
            genomes.append(g)
        self.sim, self.spec = G.sim_config_from_yaml(cfg), build_output_spec(cfg["brain"])
        self.rounds = int(x["evaluator"]["philox_rounds"])
        self.seeds = G.draw_seeds(*G.make_simulation_rngs(1), P, R)
        self.batch, self.rule = {}, {}
        for name, dt in DTYPES.items():
            b = encode_genomes(genomes, cfg["brain"], device=dev, dtype=dt,
                               dense_modulation=(self.contraction == "einsum"))
            slot = G.estimate_slot_bytes(
                height=self.sim.height, width_cells=self.sim.width, n=self.n,
                K=int(self.n * float(cfg["brain"]["max_decision_delay"])), dtype=dt, mode="live",
                max_ticks=self.sim.max_ticks,
                sparse_slot_bytes=(sparse_slot_bytes(b) if self.contraction == "sequential" else None))
            self.batch[name] = b
            self.rule[name] = int(G.choose_width(P, R, slot, dev, batch_bytes=G.genome_batch_bytes(b))[0])
        self.common = min(self.rule.values())

    def width(self, kind, dtype):
        return self.rule[dtype] if kind == "rule" else self.common

    def run(self, dtype, width):
        """One pass -> (lifespans (P, R) on cpu, stats). Fails loudly unless the simulation
        state really has `dtype` (the brain activities are checked on every iteration)."""
        b = self.batch[dtype]
        seen = set()

        def hook(_it, state, _refill):
            seen.add(state.brain.act.dtype)
        reset_memory(self.dev)
        graphs0 = G._unique_graphs()
        sync(self.dev)
        t0 = time.perf_counter()
        res = G.eval_generation_batch(b, self.spec, self.sim, self.seeds, width=width, mode="live",
                                      philox_rounds=self.rounds, contraction=self.contraction,
                                      compile=self.compile, _state_hook=hook)
        sync(self.dev)
        dt = time.perf_counter() - t0
        if seen != {DTYPES[dtype]}:
            raise DtypeProbeError(f"variant {dtype}: the simulation state had dtype(s) {sorted(map(str, seen))}, "
                                  f"expected {DTYPES[dtype]}")
        ticks = int(res.lifespans.sum())
        alloc, _res = memory(self.dev)
        return res.lifespans.cpu(), dict(seconds=round(dt, 3), run_ticks=ticks,
                                         us_per_run_tick=round(1e6 * dt / ticks, 3),
                                         iterations=res.iterations, width=res.n_slots,
                                         peak_alloc_mib=(None if alloc is None else round(alloc)),
                                         new_graphs=G._unique_graphs() - graphs0)


def reset_compiler():
    """Drop dynamo's compiled graphs (the on-disk inductor cache stays), as a fresh
    process would start. Called before each dtype's first variant."""
    torch._dynamo.reset()


def probe(s, repeats, echo=print):
    """All four variants of one Setup -> (rows, lifespans per dtype from the first pass)."""
    rows, life, current = [], {}, None
    for v, dtype, kind in VARIANTS:
        if dtype != current:
            reset_compiler()
            current = dtype
        w = s.width(kind, dtype)
        echo(f"\n[n = {s.n}] {v}: {LABELS[v]}, width {w}: untimed pass (compiles)", flush=True)
        lf, st = s.run(dtype, w)
        life.setdefault(dtype, lf)
        echo(f"    {st['seconds']:.1f} s", flush=True)
        with ML.LoadSampler() as load:
            for k in range(repeats):
                _lf, st = s.run(dtype, w)
                rows.append(dict(n=s.n, P=s.P, R=s.R, variant=v, dtype=dtype, repeat=k + 1,
                                 disturbance="", **st))
                echo(f"    pass {k + 1}: {st['seconds']:8.2f} s, {st['us_per_run_tick']:8.2f} us/run-tick, "
                     f"{st['iterations']} iterations, width {st['width']}", flush=True)
        dist = load.disturbance() or ""
        for r in rows:
            if r["n"] == s.n and r["variant"] == v:
                r["disturbance"] = dist
        if dist:
            echo(f"    DISTURBED: {dist}", flush=True)
    return rows, life


def summarise(rows):
    """Median pass per (n, variant), with the ratio to float32 at the same width kind."""
    med = {}
    for r in rows:
        med.setdefault((r["n"], r["variant"]), []).append(r)
    out = []
    for (n, v), rs in med.items():
        rs = sorted(rs, key=lambda r: r["seconds"])
        out.append(dict(rs[len(rs) // 2]))
    by = {(r["n"], r["variant"]): r for r in out}
    for r in out:
        ref = by[(r["n"], "f32_rule" if r["variant"].endswith("rule") else "f32_same")]
        r["ratio_us_per_tick"] = round(r["us_per_run_tick"] / ref["us_per_run_tick"], 2)
        r["ratio_seconds"] = round(r["seconds"] / ref["seconds"], 2)
    return out


def table_rows(summary):
    rows = [["Brain size", "Variant", "Seconds per generation", "µs per worm-tick", "Width (runs at once)",
             "vs float32"]]
    for r in summary:
        rows.append([f"n = {r['n']}", LABELS[r["variant"]], f"{r['seconds']:.2f}", f"{r['us_per_run_tick']:.2f}",
                     f"{r['width']:,}", "1.00×" if r["dtype"] == "float32" else f"{r['ratio_us_per_tick']:.2f}×"])
    return rows


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main(argv=None, idle=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", default="11,50")
    ap.add_argument("--population", type=int, default=None, help="default: 260")
    ap.add_argument("--runs", type=int, default=None, help="default: 300 at n = 11, 100 at n = 50")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-compile", action="store_true",
                    help="eager (tests on CPU: CPU float64 computes tanh with math.tanh for the bit-exact "
                         "reference, which cannot be compiled; on CUDA keep compile on, as in production)")
    a = ap.parse_args(argv)
    ns = [int(v) for v in a.n.split(",")]
    points = configs()
    missing = [n for n in ns if n not in points]
    if missing:
        raise DtypeProbeError(f"n = {missing} is in no neuron_scaling sweep")
    if a.device == "mps":
        raise DtypeProbeError("MPS has no float64")
    verdict = (idle or ML.idle_check)()
    if verdict["verdict"].startswith("busy"):
        raise DtypeProbeError(f"the machine is not idle ({verdict['verdict']}); wait and start again")
    gpu = torch.cuda.get_device_name(0) if a.device == "cuda" else a.device
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    rdir = Path(a.out) if a.out else RS.ROOT / "data" / "runtime_reports" / f"{ts}_{gpu.replace(' ', '-')}_dtype"
    if rdir.exists():
        raise DtypeProbeError(f"{rdir} exists; choose a new folder")
    cache = use_versioned_compile_cache()
    G.configure_device(a.device)
    rdir.mkdir(parents=True)
    (rdir / "system.json").write_text(json.dumps(RS.system_info(RS.torch_probe()), indent=1, default=str))
    rows, meta = [], dict(device=a.device, gpu=gpu, code=RS.code_version(), compile_cache=str(cache),
                          compile=not a.no_compile,
                          repeats=a.repeats, idle_before=verdict["verdict"], points={})
    print(f"dtype probe on {a.device} ({gpu}); compile {'on' if meta['compile'] else 'OFF'}; "
          f"code {meta['code']}", flush=True)
    for n in ns:
        P, R = SIZES.get(n, (260, 100))
        s = Setup(a.device, points[n], a.population or P, a.runs or R, compile=not a.no_compile)
        print(f"\n{'=' * 78}\nn = {n}: {s.P} genomes x {s.R} runs; width rule float32 {s.rule['float32']}, "
              f"float64 {s.rule['float64']}; common width {s.common}\n{'=' * 78}", flush=True)
        r, life = probe(s, a.repeats)
        rows += r
        agree = float((life["float32"] == life["float64"]).float().mean())
        meta["points"][n] = dict(P=s.P, R=s.R, rule=s.rule, common=s.common, lifespans_agree=round(agree, 4))
        write_csv(rdir / "dtype.csv", PASS_FIELDS, rows)          # after every n: a stop keeps them
        (rdir / "probe.json").write_text(json.dumps(meta, indent=1, default=str))
    summary = summarise(rows)
    write_csv(rdir / "summary.csv", PASS_FIELDS + ["ratio_us_per_tick", "ratio_seconds"], summary)
    with open(rdir / "dtype_table.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(table_rows(summary))
    print(f"\n{'=' * 78}\nSUMMARY (median of {a.repeats} passes)\n{'=' * 78}")
    for r in summary:
        print(f"  n = {r['n']:2d}  {LABELS[r['variant']]:34s} {r['seconds']:8.2f} s  {r['us_per_run_tick']:8.2f} us/tick"
              f"  width {r['width']:>6}  x{r['ratio_us_per_tick']:.2f}" + ("  DISTURBED" if r["disturbance"] else ""))
    for n, m in meta["points"].items():
        print(f"  n = {n}: {100 * m['lifespans_agree']:.1f}% of lifespans equal between float32 and float64")
    print(f"\nreport: {rdir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DtypeProbeError as e:
        sys.exit(f"ERROR: {e}")
