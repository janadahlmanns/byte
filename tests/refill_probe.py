#!/usr/bin/env python3
"""Slot refilling alone: the shared run queue vs waves (plan_evotorch.md, Step 35).

Four ways to schedule one generation (the same genomes and seeds, n = 50 by default):

  A  queue with refilling, compaction on (0.9)   today's production scheduling
  B  queue with refilling, compaction off (0.0)
  C  waves, no refilling, compaction on
  D  waves, no refilling, compaction off

Queue: one `eval_generation_batch` call at the width rule's width W; a slot whose run
ends takes the next run from the queue. Waves: as many whole genomes as fit (k =
floor(W / R), each with all its R runs) are encoded and evaluated alone at width k x R,
so the queue is never used; the next wave starts only when every run of this one has
ended. Waves are a reconstruction of "without refilling" -- the port never had a
queue-less variant -- built from today's code; production code is not changed.

Asserted: the per-run results (lifespans, eats, distance, final energy) are identical
in all four variants (scheduling never changes results). Any difference stops the probe.
Timing: one untimed pass per variant (compiles every wave's shapes), then --repeats
timed passes; the CSV holds every pass, the summary the medians. The probe refuses to
start on a busy machine and marks a variant during which other processes ran.

Usage
-----
    python -m tests.refill_probe                              # n = 50, P 260, R 100
    python -m tests.refill_probe --device mps --n 11 --population 12 --runs 8 --width 16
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
from tests.width_probe import SWEEPS  # noqa: E402

DT = torch.float32
RESULT_FIELDS = ("lifespans", "eats", "distance", "final_energy")
VARIANTS = {"A": ("queue", G.COMPACT_BELOW), "B": ("queue", 0.0),
            "C": ("waves", G.COMPACT_BELOW), "D": ("waves", 0.0)}
LABELS = {"A": "queue + refilling, compaction on (today)", "B": "queue + refilling, compaction off",
          "C": "waves (no refilling), compaction on", "D": "waves (no refilling), compaction off"}
CSV_FIELDS = ["variant", "label", "schedule", "compact_below", "repeat", "seconds", "iterations",
              "slot_iterations", "slot_capacity", "utilisation_pct", "compactions", "waves",
              "width", "disturbance"]


class RefillProbeError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# pure helpers (tests/test_refill_probe.py)
# ---------------------------------------------------------------------------

def split_waves(P, R, width):
    """Genome index ranges of the waves: k = floor(width / R) whole genomes per wave,
    the last wave takes the rest. A width below R cannot hold one genome's runs."""
    if width < R:
        raise RefillProbeError(f"width {width} < R = {R}: a wave must hold one genome's runs")
    k = width // R
    return [(a, min(a + k, P)) for a in range(0, P, k)]


def wave_seeds(seeds, a, b):
    """The seeds of genomes a..b-1: their rows of the per-genome seeds, the shared
    run seeds unchanged (they are common to every genome)."""
    return G.SeedSet(run_seeds=seeds.run_seeds, noise_seeds=seeds.noise_seeds[a:b],
                     decision_seeds=seeds.decision_seeds[a:b])


def first_difference(ref, got):
    """None, or (field, genome, run, ref value, got value) of the first difference."""
    for f in RESULT_FIELDS:
        x, y = ref[f], got[f]
        if x.shape != y.shape:
            return (f, "shape", tuple(x.shape), tuple(y.shape), None)
        bad = (x != y).nonzero()
        if len(bad):
            p, r = (int(v) for v in bad[0])
            return (f, p, r, int(x[p, r]), int(y[p, r]))
    return None


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------

class Setup:
    """The population (as tests/width_probe.Setup builds it), its seeds and the width."""

    def __init__(self, dev, cfg, P, R, width=None):
        x = cfg["experiment"]
        x["population_size"], x["n_runs"] = P, R
        self.cfg, self.dev, self.P, self.R = cfg, dev, P, R
        self.n = int(cfg["brain"]["n_neurons"])
        self.contraction = G.live_contraction(dev)
        rng = np.random.default_rng(5)
        self.genomes = []
        for i in range(P):                      # generation-1-like: random + some mutations
            g = generate_random_genome(cfg, rng_seed=i)
            for _ in range(i % 4):
                g = generate_genome_mutate_simple(g, 0.1, 0.2, rng)
            self.genomes.append(g)
        self.sim, self.spec = G.sim_config_from_yaml(cfg), build_output_spec(cfg["brain"])
        self.rounds = int(x["evaluator"]["philox_rounds"])
        self.seeds = G.draw_seeds(*G.make_simulation_rngs(1), P, R)
        self.batch = self.encode(0, P)
        if width is None:
            slot = G.estimate_slot_bytes(
                height=self.sim.height, width_cells=self.sim.width, n=self.n,
                K=int(self.n * float(cfg["brain"]["max_decision_delay"])), dtype=DT, mode="live",
                max_ticks=self.sim.max_ticks,
                sparse_slot_bytes=(sparse_slot_bytes(self.batch) if self.contraction == "sequential"
                                   else None))
            width, self.why = G.choose_width(P, R, slot, dev, batch_bytes=G.genome_batch_bytes(self.batch))
        else:
            self.why = "given (--width)"
        self.W = int(width)
        self.waves = split_waves(P, R, self.W)

    def encode(self, a, b):
        return encode_genomes(self.genomes[a:b], self.cfg["brain"], device=self.dev, dtype=DT,
                              dense_modulation=(self.contraction == "einsum"))

    def _eval(self, batch, seeds, width, compact_below):
        return G.eval_generation_batch(batch, self.spec, self.sim, seeds, width=width, mode="live",
                                       philox_rounds=self.rounds, contraction=self.contraction,
                                       compile=True, compact_below=compact_below)

    def run(self, variant):
        """One pass -> (results {field: (P, R) cpu tensor}, stats dict, seconds)."""
        schedule, cb = VARIANTS[variant]
        sync(self.dev)
        t0 = time.perf_counter()
        if schedule == "queue":
            parts = [(0, self._eval(self.batch, self.seeds, self.W, cb))]
        else:
            parts = []
            for a, b in self.waves:
                # encoded per wave: what a queue-less scheduler holds at a time
                parts.append((a, self._eval(self.encode(a, b), wave_seeds(self.seeds, a, b),
                                            (b - a) * self.R, cb)))
        sync(self.dev)
        dt = time.perf_counter() - t0
        res = {f: torch.cat([getattr(r, f).cpu() for _, r in parts]) for f in RESULT_FIELDS}
        if [a for a, _ in parts] != sorted(a for a, _ in parts):
            raise RefillProbeError("waves out of order")
        st = dict(iterations=sum(r.iterations for _, r in parts),
                  slot_iterations=sum(r.slot_iterations for _, r in parts),
                  slot_capacity=sum(r.slot_capacity for _, r in parts),
                  compactions=sum(r.compactions for _, r in parts), waves=len(parts),
                  width=max(r.n_slots for _, r in parts))
        st["utilisation_pct"] = round(100 * st["slot_iterations"] / st["slot_capacity"], 1)
        return res, st, dt


def probe(s, repeats, echo=print):
    """Every variant: one untimed pass, then `repeats` timed ones. -> rows."""
    ref, rows = None, []
    for v in VARIANTS:
        echo(f"\n[{v}] {LABELS[v]}: untimed pass (compiles)", flush=True)
        res, st, dt = s.run(v)
        if ref is None:
            ref = res
        diff = first_difference(ref, res)
        if diff:
            raise RefillProbeError(f"variant {v} differs from A: {diff[0]} genome {diff[1]} run "
                                   f"{diff[2]}: {diff[3]} vs {diff[4]}")
        echo(f"    {dt:.1f} s, results identical to A", flush=True)
        with ML.LoadSampler() as load:
            for k in range(repeats):
                res, st, dt = s.run(v)
                diff = first_difference(ref, res)
                if diff:
                    raise RefillProbeError(f"variant {v} pass {k + 1} differs from A: {diff}")
                rows.append(dict(variant=v, label=LABELS[v], schedule=VARIANTS[v][0],
                                 compact_below=VARIANTS[v][1], repeat=k + 1, seconds=round(dt, 3),
                                 disturbance="", **st))
                echo(f"    pass {k + 1}: {dt:8.2f} s, {st['iterations']} iterations, "
                     f"{st['utilisation_pct']}% busy, {st['compactions']} compactions, "
                     f"{st['waves']} wave(s)", flush=True)
        dist = load.disturbance() or ""
        for r in rows:
            if r["variant"] == v:
                r["disturbance"] = dist
        if dist:
            echo(f"    DISTURBED: {dist}", flush=True)
    return rows


def summary(rows):
    """Per variant: median seconds and the pass with that time."""
    out = {}
    for v in VARIANTS:
        rs = sorted((r for r in rows if r["variant"] == v), key=lambda r: r["seconds"])
        if rs:
            out[v] = rs[len(rs) // 2]
    return out


def write(rdir, rows, meta):
    with open(rdir / "refill.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    (rdir / "probe.json").write_text(json.dumps(meta, indent=1, default=str))


def main(argv=None, idle=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--population", type=int, default=260)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default=None, help="default: the config's evaluator.device")
    ap.add_argument("--width", type=int, default=None, help="default: the width rule's (tests)")
    ap.add_argument("--out", default=None, help="default: data/runtime_reports/<time>_<gpu>_refill")
    a = ap.parse_args(argv)
    points = {}
    for sw in SWEEPS:
        for _, cfg in RS.expand_sweep(sw):
            points.setdefault(cfg["brain"]["n_neurons"], cfg)
    if a.n not in points:
        raise RefillProbeError(f"n = {a.n} is in no neuron_scaling sweep (points: {sorted(points)})")
    cfg = points[a.n]
    dev = a.device or cfg["experiment"]["evaluator"]["device"]
    verdict = (idle or ML.idle_check)()
    if verdict["verdict"].startswith("busy"):
        raise RefillProbeError(f"the machine is not idle ({verdict['verdict']}); wait and start again")
    cache = use_versioned_compile_cache()
    G.configure_device(dev)
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    s = Setup(dev, cfg, a.population, a.runs, a.width)
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    rdir = Path(a.out) if a.out else RS.ROOT / "data" / "runtime_reports" / f"{ts}_{gpu.replace(' ', '-')}_refill"
    if rdir.exists():
        raise RefillProbeError(f"{rdir} exists; choose a new folder")
    rdir.mkdir(parents=True)
    (rdir / "system.json").write_text(json.dumps(RS.system_info(RS.torch_probe()), indent=1, default=str))
    meta = dict(n=s.n, P=s.P, R=s.R, width=s.W, width_reason=s.why, waves=s.waves, device=dev, gpu=gpu,
                contraction=s.contraction, compile=True, repeats=a.repeats, code=RS.code_version(),
                compile_cache=str(cache), idle_before=verdict["verdict"])
    print(f"refill probe on {dev} ({gpu}): n = {s.n}, {s.P} genomes x {s.R} runs = {s.P * s.R} runs; "
          f"width W = {s.W} ({s.why}); waves: {len(s.waves)} of up to {s.W // s.R} genomes; "
          f"code {meta['code']}", flush=True)
    rows = probe(s, a.repeats)
    write(rdir, rows, meta)
    med = summary(rows)
    print(f"\n{'=' * 78}\nSUMMARY (median of {a.repeats} passes; results identical in all variants)\n{'=' * 78}")
    for v, r in med.items():
        print(f"  {v} {LABELS[v]:42s} {r['seconds']:8.2f} s  {r['utilisation_pct']:5.1f}% busy  "
              f"{r['iterations']:6d} iterations  x{med['A']['seconds'] and r['seconds'] / med['A']['seconds']:.2f} "
              f"vs A" + ("  DISTURBED" if r["disturbance"] else ""))
    if "C" in med and "A" in med:
        print(f"\n  refilling (C vs A): x{med['C']['seconds'] / med['A']['seconds']:.2f}; "
              f"compaction (B vs A): x{med['B']['seconds'] / med['A']['seconds']:.2f}; "
              f"both (D vs A): x{med['D']['seconds'] / med['A']['seconds']:.2f}")
    print(f"\nreport: {rdir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RefillProbeError as e:
        sys.exit(f"ERROR: {e}")
