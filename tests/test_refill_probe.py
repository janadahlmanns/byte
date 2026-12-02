#!/usr/bin/env python3
"""Tests for tests/refill_probe.py (plan_evotorch.md, Step 35).

  [1] split_waves: every genome exactly once, in order; the last wave takes the rest;
      a width below R is refused
  [2] wave_seeds: genome rows sliced, run seeds shared
  [3] identity (n = 11, P 12, R 8, width 2 genomes): A, B, C and D give identical
      per-run results, A equals a plain eval_generation_batch call, the waves are as
      planned; the bookkeeping (utilisation = slot-iterations / capacity)
  [4] first_difference names the field, genome and run
  controls: a wave runner that drops the last genome -> refused; one that hands genome
      i the seeds of genome i+1 -> the identity check stops the probe; a busy machine
      -> the probe refuses to start

Usage
-----
    python -m tests.test_refill_probe
"""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mvb_torch.generation as G  # noqa: E402
import simulate.run_selected as RS  # noqa: E402
import tests.refill_probe as RP  # noqa: E402
from tests.devices import accelerators  # noqa: E402
from tests.width_probe import SWEEPS  # noqa: E402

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


def device():
    acc = accelerators()
    return acc[0] if acc else "cpu"


def config(n):
    for sw in SWEEPS:
        for _, cfg in RS.expand_sweep(sw):
            if cfg["brain"]["n_neurons"] == n:
                return cfg
    raise AssertionError(f"no sweep point n = {n}")


def quiet(*_a, **_k):
    pass


def test_split():
    print("[1] split_waves")
    w = RP.split_waves(12, 8, 16)
    check("12 genomes, 2 per wave -> 6 waves", w == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12)])
    w = RP.split_waves(260, 100, 8949)
    flat = [g for a, b in w for g in range(a, b)]
    check(f"260 genomes at W 8,949 -> {len(w)} waves of <= 89, each genome once, in order",
          flat == list(range(260)) and all(b - a <= 89 for a, b in w) and len(w) == 3)
    check("the last wave takes the rest", RP.split_waves(10, 4, 12) == [(0, 3), (3, 6), (6, 9), (9, 10)])
    check("a width below R is refused", raises(lambda: RP.split_waves(10, 8, 7), RP.RefillProbeError))


def test_seeds():
    print("[2] wave_seeds")
    s = G.draw_seeds(*G.make_simulation_rngs(1), 6, 4)
    w = RP.wave_seeds(s, 2, 5)
    check("genome rows 2..4 sliced, run seeds shared",
          (w.noise_seeds == s.noise_seeds[2:5]).all() and (w.decision_seeds == s.decision_seeds[2:5]).all()
          and w.run_seeds is s.run_seeds)


def test_identity(tmp):
    print(f"[3] identity, n = 11, P 12, R 8, width 16 ({device()})")
    s = RP.Setup(device(), config(11), 12, 8, width=16)
    check("6 waves of 2 genomes", s.waves == RP.split_waves(12, 8, 16) and len(s.waves) == 6)
    rows = RP.probe(s, 1, echo=quiet)
    check("4 variants x 1 pass recorded", [r["variant"] for r in rows] == ["A", "B", "C", "D"])
    by = {r["variant"]: r for r in rows}
    check("queue: 1 wave at width 16; waves: 6 waves", by["A"]["waves"] == 1 and by["C"]["waves"] == 6
          and by["A"]["width"] == 16)
    check("compaction off -> 0 compactions (B, D)", by["B"]["compactions"] == 0 and by["D"]["compactions"] == 0)
    check("utilisation = slot-iterations / capacity",
          all(abs(r["utilisation_pct"] - round(100 * r["slot_iterations"] / r["slot_capacity"], 1)) < 1e-9
              for r in rows))
    res_a, _st, _dt = s.run("A")
    plain = G.eval_generation_batch(s.batch, s.spec, s.sim, s.seeds, width=16, mode="live",
                                    philox_rounds=s.rounds, contraction=s.contraction, compile=True)
    check("A equals a plain eval_generation_batch call",
          RP.first_difference(res_a, {f: getattr(plain, f).cpu() for f in RP.RESULT_FIELDS}) is None)
    return s


def test_controls(s):
    print("[4] first_difference and controls")
    ref, _st, _dt = s.run("A")
    bad = {f: v.clone() for f, v in ref.items()}
    bad["eats"][3, 5] += 1
    check("first_difference names field, genome and run", RP.first_difference(ref, bad)[:3] == ("eats", 3, 5))

    orig_split = list(s.waves)
    s.waves = orig_split[:-1]                         # control: the last genomes dropped
    check("control: a wave runner dropping genomes is refused",
          raises(lambda: RP.probe(s, 1, echo=quiet), RP.RefillProbeError))
    s.waves = orig_split

    orig = RP.wave_seeds

    def shifted(seeds, a, b):                         # control: genome i gets genome i+1's seeds
        P = seeds.noise_seeds.shape[0]
        idx = [(i + 1) % P for i in range(a, b)]
        return G.SeedSet(run_seeds=seeds.run_seeds, noise_seeds=seeds.noise_seeds[idx],
                         decision_seeds=seeds.decision_seeds[idx])
    RP.wave_seeds = shifted
    try:
        err = raises(lambda: RP.probe(s, 1, echo=quiet), RP.RefillProbeError)
    finally:
        RP.wave_seeds = orig
    check("control: wrong seeds per wave -> the identity check stops the probe",
          err and "differs from A" in err)

    with tempfile.TemporaryDirectory() as tmp:
        err = raises(lambda: RP.main(["--device", device(), "--n", "11", "--population", "4", "--runs", "4",
                                      "--out", f"{tmp}/x"],
                                     idle=lambda: {"verdict": "busy: GPU load up to 97%"}), RP.RefillProbeError)
        check("control: a busy machine -> refused before anything runs",
              err and "not idle" in err and not os.path.exists(f"{tmp}/x"))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_split()
        test_seeds()
        s = test_identity(tmp)
        test_controls(s)
    failed = [n for n, ok in _RESULTS if not ok]
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
