"""Drop-in replacement for `mvb.simulation_API.eval_generation`, backed by the batched
evaluator (plan_evotorch.md Step 6, option A).

`simulate/run_ea.py` calls `eval_generation` in exactly two places and, with tracking
off, uses only three fields of its result per genome. So the batched evaluator can take
over those two calls while selection, mutation and every HDF5 write stay the scalar
code. `make_tensor_evaluator` returns a function with `eval_generation`'s signature and
return structure; `run_ea` does not know which one answered.

Randomness follows the config knob that already exists: with
`experiment.predrawn_randomness.enabled` the evaluator runs in pre-drawn mode on
CPU/float64 with the bit-exact `sequential` contraction; otherwise it runs live with
`einsum` (plan 5.4). There is deliberately no second switch for this.

Tracking (plan Step 7): with per-run tracking on, the evaluator writes the same HDF5
file `eval_generation` writes, through the scalar's own `simulate/hdf5_utils.py`
functions' layout, from the main process after the generation (no lock). The arrays come
from `mvb_torch.tracking`. Since Step 32 the writing goes through one open file per
generation (`mvb_torch.h5_writer`), optionally staged on a local disk
(`experiment.evaluator.tracking_stage_dir`). `run_ea` never tracks (it switches tracking off); `run_batch`
does.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import numpy as np
import torch

from mvb.simulation_helper_functions import make_experiment_dir
from simulate.hdf5_utils import (
    create_hdf5_file,
    save_eta_to_hdf5,
    save_genome_properties_to_hdf5,
    save_heatmaps_to_hdf5,
    save_modulation_to_hdf5,
    save_per_tick_to_hdf5,
    save_tonic_activations_to_hdf5,
    save_variant_summary_to_hdf5,
    save_wiring_to_hdf5,
)

from . import h5_writer
from . import philox
from . import tracking as trk
from .decision import build_output_spec
from .generation import (BASE_BYTES, COMPACT_BELOW, SeedSet, SimConfig, choose_width, configure_device,
                         draw_seeds,
                         estimate_slot_bytes, eval_generation_batch, genome_batch_bytes,
                         live_contraction)
from .compile_cache import use_versioned_compile_cache
from .genome_codec import encode_genomes, sparse_slot_bytes

# Printed once per generation. tests/test_ea_tensor.py looks for it to prove the tensor
# path actually ran -- a toggle that silently did nothing would otherwise make the
# scalar-vs-tensor comparison pass by comparing the scalar EA with itself.
MARKER = "[tensor-evaluator]"

_REQUIRED = ("backend", "device", "dtype")
# Optional, and printed in the evaluator's first line, so its value is never hidden
# (plan Step 32): where the tracking file is written before it is copied to its folder.
# Absent or 'none': written in place. Not required, so the configs of earlier commits
# (tests/version_runs.py) and the tests' evaluator dicts stay valid.
# compact_below (plan Step 34): the slot-compaction threshold (R2), a fraction in [0, 1];
# absent: COMPACT_BELOW (0.9), the production value. Speed only -- results are identical
# for every value (tests/test_scheduling.py) -- so replay is unaffected. 0 never compacts.
_OPTIONAL = ("tracking_stage_dir", "compact_below")
# Keys that existed once and were removed: refused with an explanation, never ignored.
_REMOVED = {
    "slots_per_genome": "slots_per_genome was removed (plan_evotorch.md Step 8, R3): the "
                        "width is now chosen automatically from device memory -- every run "
                        "at once unless memory caps it. Delete the key.",
}
# Live mode only: the Philox round count (plan Step 8, R1.1). Required there, refused in
# pre-drawn mode, where it would have no effect.
_LIVE_ONLY = ("philox_rounds", "compile")
_DTYPES = {"float32": torch.float32, "float64": torch.float64}

def _predrawn_enabled(randomness_cfg: Optional[Dict[str, Any]]) -> bool:
    return randomness_cfg is not None and bool(randomness_cfg.get("enabled", False))


def validate_evaluator_cfg(evaluator_cfg: Dict[str, Any],
                           randomness_cfg: Optional[Dict[str, Any]]):
    """Check the `experiment.evaluator` block. No defaults: every key is required.
    Returns (device, dtype, philox_rounds or None in pre-drawn mode)."""
    for key, why in _REMOVED.items():
        if key in evaluator_cfg:
            raise KeyError(f"[ERROR] experiment.evaluator.{why}")
    predrawn = _predrawn_enabled(randomness_cfg)
    required = _REQUIRED if predrawn else _REQUIRED + _LIVE_ONLY
    missing = [k for k in required if k not in evaluator_cfg]
    if missing:
        raise KeyError(f"[ERROR] experiment.evaluator is missing {missing}")
    if predrawn and any(k in evaluator_cfg for k in _LIVE_ONLY):
        bad = [k for k in _LIVE_ONLY if k in evaluator_cfg]
        raise KeyError(
            f"[ERROR] experiment.evaluator {bad} have no effect with predrawn_randomness "
            f"enabled (pre-drawn bundles are not Philox, and the bit-exact reference path "
            f"is never compiled); remove them."
        )
    extra = [k for k in evaluator_cfg if k not in _REQUIRED + _LIVE_ONLY + _OPTIONAL]
    if extra:
        raise KeyError(
            f"[ERROR] experiment.evaluator has unknown keys {extra}. Randomness is not "
            f"set here: it follows experiment.predrawn_randomness."
        )
    if evaluator_cfg["backend"] != "tensor":
        raise ValueError("validate_evaluator_cfg is for backend: tensor")

    dtype_name = evaluator_cfg["dtype"]
    if dtype_name not in _DTYPES:
        raise ValueError(f"[ERROR] evaluator.dtype must be one of {sorted(_DTYPES)}")
    device = torch.device(evaluator_cfg["device"])
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("[ERROR] evaluator.device is mps but MPS is not available")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("[ERROR] evaluator.device is cuda but CUDA is not available")
    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError(f"[ERROR] unsupported evaluator.device {device}")
    if device.type == "mps" and dtype_name == "float64":
        raise ValueError("[ERROR] MPS has no float64 (reproducibility.md 3.1); use "
                         "dtype: float32 on mps, or device: cpu for float64")


    if predrawn:
        if device.type != "cpu" or dtype_name != "float64":
            raise ValueError(
                "[ERROR] predrawn_randomness with the tensor evaluator requires "
                "device: cpu and dtype: float64 -- pre-drawn mode is the bit-exact "
                "reference path (plan 5.4, reproducibility.md 3)."
            )
        rounds, compile_ = None, False
    else:
        rounds = philox.check_rounds(evaluator_cfg["philox_rounds"])
        compile_ = evaluator_cfg["compile"]
        if not isinstance(compile_, bool):
            raise ValueError(f"[ERROR] evaluator.compile must be true or false, got "
                             f"{compile_!r}")
    return device, _DTYPES[dtype_name], rounds, compile_


def compact_below_of(evaluator_cfg: Dict[str, Any]) -> float:
    """`experiment.evaluator.compact_below` (plan Step 34): a number in [0, 1], else a
    loud error; absent -> COMPACT_BELOW (0.9). Booleans and strings are refused."""
    if "compact_below" not in evaluator_cfg:
        return COMPACT_BELOW
    v = evaluator_cfg["compact_below"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
        raise ValueError(f"[ERROR] evaluator.compact_below must be a number in [0, 1] "
                         f"(0.9 = compact once at most 90% of the slots are running; "
                         f"0 = never), got {v!r}")
    return float(v)


def make_tensor_evaluator(evaluator_cfg: Dict[str, Any], cfg: Dict[str, Any],
                          randomness_cfg: Optional[Dict[str, Any]]):
    """Return a function with `eval_generation`'s signature, backed by the tensor
    evaluator. Validates the whole configuration up front, so a bad combination fails
    before any simulation runs.

    Live mode needs no generator of its own: its random numbers are computed from each
    run's `noise_seed` / `decision_seed` (`mvb_torch.philox`), the per-run seeds this
    evaluator draws from run_ea's streams and returns -- and run_ea stores -- exactly as
    `eval_generation` does. So a stored run can be replayed alone (plan Step 8, R1)."""
    device, dtype, rounds, compile_ = validate_evaluator_cfg(evaluator_cfg, randomness_cfg)
    configure_device(device)      # CUDA: TF32 off, reproducible cuBLAS -- before any work
    # Step 18b: compiled modules in their own versioned folder, before the first compile.
    cache_dir = use_versioned_compile_cache() if compile_ else None
    predrawn = _predrawn_enabled(randomness_cfg)
    spec = build_output_spec(cfg["brain"])
    stage_dir = h5_writer.check_stage_dir(evaluator_cfg.get("tracking_stage_dir"))
    compact_below = compact_below_of(evaluator_cfg)

    mode = "predrawn" if predrawn else "live"
    contraction = "sequential" if predrawn else live_contraction(device)
    rng = "predrawn-bundles" if predrawn else f"philox4x32-{rounds}"
    print(f"{MARKER} backend=tensor mode={mode} device={device} "
          f"dtype={str(dtype).split('.')[-1]} width=auto "
          f"contraction={contraction} rng={rng} compile={'on' if compile_ else 'off'}"
          + (f" tf32=off gpu={torch.cuda.get_device_name(device)}" if device.type == "cuda" else "")
          + (f" threads={torch.get_num_threads()}" if device.type == "cpu" else "")
          + (f" compile_cache={cache_dir}" if cache_dir else "")
          + f" tracking_stage={stage_dir if stage_dir else 'none'}"
          + f" compact_below={compact_below:g}")

    def evaluate(genomes, cfg_, EXPERIMENT_FOLDER, SIMULATION_NAME,
                 ENABLE_PER_RUN_TRACKING, ENABLE_PER_TICK_TRACKING,
                 ENABLE_HEAT_MAP_TRACKING, VIZ_ENABLED, VIZ_BRAIN_ENABLED, VIZ_FPS,
                 VIZ_BRAIN_FPS, N_VARIANTS, rng_noise, rng_decision, rng_world,
                 brain_module_name, MAX_TICKS, N_RUNS, grid_width, grid_height,
                 start_pos, worm_speed, worm_energy_capacity, worm_metabolic_rate,
                 worm_movement_cost, sensor_cfg, feeding_cfg, brain_cfg,
                 pre_computed_seeds_dict=None, replay_info=None, switch_phases=None,
                 randomness_cfg=None):
        # --- what the tensor path cannot do: fail, never skip silently ------------
        if VIZ_ENABLED or VIZ_BRAIN_ENABLED:
            raise NotImplementedError("visualisation needs the scalar evaluator")
        if brain_module_name != "plasticity":
            raise ValueError(f"the tensor evaluator implements only the 'plasticity' "
                             f"brain, not {brain_module_name!r}")
        if int(worm_speed) != 1:
            raise ValueError(f"worm speed must be 1 (the scalar model's v1), got {worm_speed}")
        if _predrawn_enabled(randomness_cfg) != predrawn:
            raise ValueError("randomness_cfg changed between setup and evaluation")
        if len(genomes) != N_VARIANTS:
            raise ValueError(f"{len(genomes)} genomes but N_VARIANTS={N_VARIANTS}")
        P, R = N_VARIANTS, N_RUNS
        flags = trk.TrackingFlags.effective(
            ENABLE_PER_RUN_TRACKING, ENABLE_PER_TICK_TRACKING, ENABLE_HEAT_MAP_TRACKING)

        # --- one-time HDF5 initialisation, as eval_generation does it -------------
        hdf5_path = None
        if flags.per_run:
            skip_timestamp = replay_info is not None and replay_info.get('mode') != 'test'
            hdf5_path = make_experiment_dir(EXPERIMENT_FOLDER, SIMULATION_NAME,
                                            skip_timestamp=skip_timestamp)
            print(f"[batch] writing to {hdf5_path}\n")
            fs = h5_writer.filesystem_of(Path(hdf5_path).parent)
            if fs["network"] and stage_dir is None and (ENABLE_PER_TICK_TRACKING or ENABLE_HEAT_MAP_TRACKING):
                print(f"{MARKER} note: the tracking file is on a network filesystem "
                      f"({fs['fstype']} at {fs['mount']}); writing it is slow there. "
                      f"experiment.evaluator.tracking_stage_dir can point to a local folder.")
            create_hdf5_file(hdf5_path, cfg_)
            with h5py.File(hdf5_path, 'a') as f:
                f.attrs['tracking_per_run_enabled'] = int(ENABLE_PER_RUN_TRACKING)
                f.attrs['tracking_per_tick_enabled'] = int(ENABLE_PER_TICK_TRACKING)
                f.attrs['tracking_heatmap_enabled'] = int(ENABLE_HEAT_MAP_TRACKING)

        # --- seeds: from the SAME generators run_ea passes, so the streams advance
        #     across generations exactly as they do for eval_generation (F5.3) ------
        if pre_computed_seeds_dict is not None:
            seeds = SeedSet(
                run_seeds=np.asarray(pre_computed_seeds_dict[0]["run_seeds"]),
                noise_seeds=np.stack([np.asarray(pre_computed_seeds_dict[v]["noise_seeds"])
                                      for v in range(P)]),
                decision_seeds=np.stack([np.asarray(pre_computed_seeds_dict[v]["decision_seeds"])
                                         for v in range(P)]),
            )
        else:
            seeds = draw_seeds(rng_noise, rng_decision, rng_world, P, R)

        if flags.per_run:
            save_genome_properties_to_hdf5(hdf5_path, genomes, replay_info=replay_info)
            with h5py.File(hdf5_path, 'a') as f:
                if 'elite_genomes' in f:
                    f['elite_genomes'].create_dataset('run_seeds', data=seeds.run_seeds)
                else:
                    f.create_dataset('run_seeds', data=seeds.run_seeds)

        sim = SimConfig(
            max_ticks=int(MAX_TICKS), n_runs=int(R),
            height=int(grid_height), width=int(grid_width),
            start_pos=(int(start_pos[0]), int(start_pos[1])),
            energy_capacity=int(worm_energy_capacity),
            metabolic_rate=int(worm_metabolic_rate),
            movement_cost=int(worm_movement_cost),
            active_sensors=tuple(sensor_cfg),
            feeding_cfg=feeding_cfg,
            switch_phases=tuple(switch_phases or ()),
            noise_level=float(brain_cfg["noise_level"]),
        )

        # The dense modulation tensor is needed only by the einsum contraction; the
        # sequential one sums the sparse lists (plan Step 11).
        # Peak memory of this generation alone (plan Step 15): a counter reset, no sync.
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        sparse = contraction == "sequential"
        batch = encode_genomes(genomes, brain_cfg, device=device, dtype=dtype,
                               dense_modulation=not sparse)

        # Width (R3): from the device's total memory, the config and the encoded batch.
        # Upper bounds (K from n_neurons x max_decision_delay, all n^2 connections
        # tracked) are used where they exist. On the sparse path the per-slot
        # modulation copy depends on the genomes' (L, E), so the width can differ
        # between generations -- which never changes results (width is scheduling).
        n = int(brain_cfg["n_neurons"])
        slot_bytes = estimate_slot_bytes(
            height=sim.height, width_cells=sim.width, n=n,
            K=int(n * float(brain_cfg["max_decision_delay"])), dtype=dtype, mode=mode,
            max_ticks=sim.max_ticks,
            sparse_slot_bytes=(sparse_slot_bytes(batch) if sparse else None),
            tracked_connections=(n * n if flags.per_tick else 0 if flags.heat_map else None),
        )
        width, width_reason = choose_width(
            P, R, slot_bytes, device, batch_bytes=genome_batch_bytes(batch))
        tracker = (trk.Tracker(genomes, flags, R, width, sim.active_sensors, device, dtype)
                   if flags.per_run else None)
        res = eval_generation_batch(
            batch, spec, sim, seeds,
            width=width, mode=mode,
            max_brain_ticks=int(randomness_cfg["max_brain_ticks"]) if predrawn else None,
            philox_rounds=rounds, contraction=contraction, compile=compile_,
            compact_below=compact_below, tracker=tracker,
        )
        lifespans = res.lifespans.cpu().numpy()
        wall = time.perf_counter() - t0
        print(f"{MARKER} {P} genomes x {R} runs in {wall:.2f}s ({res.iterations} "
              f"iterations, {1000 * wall / res.iterations:.0f} ms/iteration, slot "
              f"utilisation {res.utilisation:.0%}, longest run {int(lifespans.max())} ticks, "
              f"{res.compactions} compactions, width {res.n_slots} -> {res.final_width}; "
              f"width: {width_reason})")
        print(generation_stats_line(device, wall, int(lifespans.sum()), width, P * R,
                                    BASE_BYTES + genome_batch_bytes(batch) + P * R * slot_bytes))
        # Inside the time above (plan Step 25): compiling plus one 512-slot iteration;
        # printed also without compile (0.00 s), so a missing line means an old log.
        print(f"{MARKER} compile: warm-up {res.warmup_s:.2f} s, {res.new_graphs} new graph(s)")

        if flags.per_run:
            t1 = time.perf_counter()
            tw: Dict[str, float] = {}
            write_tracking(hdf5_path, genomes, res, seeds, tracker, sim,
                           stage_dir=stage_dir, timings=tw)
            print(f"{MARKER} tracking written in {time.perf_counter() - t1:.2f}s ("
                  + ", ".join(f"{k} {v:.2f}s" for k, v in tw.items()) + ")")
            print(f"[batch] Simulation completed. Saved to {hdf5_path.name}")

        # --- the structure run_ea reads (F6.5), with eval_generation's dtypes ----
        all_lifespans = {
            v: {
                "lifespan_vector": lifespans[v].astype("i4"),
                "seeds_noise_all_runs": seeds.noise_seeds[v],
                "seeds_decision_all_runs": seeds.decision_seeds[v],
            }
            for v in range(P)
        }
        return all_lifespans, seeds.run_seeds

    return evaluate


def generation_stats_line(device, wall, run_ticks, width, n_all, all_runs_bytes):
    """The second per-generation line (plan Step 15), read by simulate/run_selected.py.

    run-ticks: the sum of all P x R lifespans (worm-ticks simulated), so the time per
    run-tick does not depend on how long the worms lived. Memory: torch's peak since the
    reset before encoding (CUDA); MPS has no peak counter, so its driver allocation at
    the end of the generation; nothing on the CPU. `all_runs_bytes` is the width rule's
    estimate for holding every run at once (BASE_BYTES + genomes + P*R slots)."""
    mib = lambda b: int(round(b / 2**20))   # noqa: E731
    if device.type == "cuda":
        mem = (f"peak reserved {mib(torch.cuda.max_memory_reserved(device))} MiB, "
               f"peak allocated {mib(torch.cuda.max_memory_allocated(device))} MiB")
    elif device.type == "mps":
        mem = (f"driver allocated {mib(torch.mps.driver_allocated_memory())} MiB at the "
               f"end of the generation (mps has no peak counter)")
    else:
        mem = "unavailable on cpu"
    return (f"{MARKER} stats: run-ticks {run_ticks}, "
            f"{1e6 * wall / max(run_ticks, 1):.2f} us/run-tick; memory: {mem}; "
            f"width {width} of {n_all}, all runs need ~{mib(all_runs_bytes)} MiB (est.)")


class _PerCallSink:
    """The writes as before Step 32: simulate/hdf5_utils.py's functions, each opening
    and closing the file. Kept as the reference for tests/test_h5_writer.py and for the
    before/after measurement (tests/tracking_bench.py); not used by run_batch."""

    def __init__(self, path):
        self.p = path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def variant_summary(self, v, a):
        save_variant_summary_to_hdf5(self.p, v, a)

    def wiring(self, v, a):
        save_wiring_to_hdf5(self.p, v, a)

    def modulation(self, v, a):
        save_modulation_to_hdf5(self.p, v, a)

    def eta(self, v, a):
        save_eta_to_hdf5(self.p, v, a)

    def tonic_activations(self, v, a):
        save_tonic_activations_to_hdf5(self.p, v, a)

    def per_tick(self, v, r, a):
        save_per_tick_to_hdf5(self.p, v, r, a)

    def heatmap(self, v, r, a):
        save_heatmaps_to_hdf5(self.p, v, r, a)


def tracking_size_bound(lifespans, tracker, sim: SimConfig) -> int:
    """Upper bound of the bytes `write_tracking` adds: the uncompressed arrays plus 4 KiB
    of HDF5 headers per dataset and group. Used for the staging folder's space check."""
    flags = tracker.flags
    P, R = lifespans.shape
    base = np.dtype(trk.PER_TICK_BASE_DTYPE).itemsize
    total = 0
    for v in range(P):
        C = len(tracker.conns[v])
        total += R * (64 + 8 * C) + 5 * 4096 + 4096         # summary, wiring, small ones
        if flags.per_tick:
            total += int((lifespans[v] + 1).sum()) * (base + 4 * C) + R * 2 * 4096
        if flags.heat_map:
            total += R * (sim.height * sim.width * 4 + 2 * 4096)
    return int(total)


def write_tracking(hdf5_path, genomes, res, seeds: SeedSet, tracker, sim: SimConfig,
                   stage_dir=None, timings=None, per_call=False):
    """Write every variant's tracking datasets, in the order and with the layout
    `eval_variant` uses (plan D7).

    Step 32: one open file for the generation (`h5_writer.TrackingFile`), optionally
    staged in `stage_dir`; and streamed, one variant at a time (the per-run rows come
    sorted by genome), so only one variant's per-tick tables and heat maps are in memory.
    `per_call=True` writes through the old per-call functions instead (reference only).
    `timings` (a dict) receives build_s, h5_s and, when staged, stage_in_s / stage_out_s."""
    flags = tracker.flags
    P, R = len(genomes), sim.n_runs
    timings = {} if timings is None else timings
    lifespans = res.lifespans.cpu().numpy()
    eats = res.eats.cpu().numpy()
    distance = res.distance.cpu().numpy()
    final_energy = res.final_energy.cpu().numpy()
    final_w = tracker.final_w[: P * R].cpu().numpy().reshape(P, R, tracker.C)
    if per_call and stage_dir is not None:
        raise ValueError("per_call writing is the unstaged reference; no stage_dir")
    if stage_dir is not None:
        h5_writer.check_stage_space(stage_dir, tracking_size_bound(lifespans, tracker, sim),
                                    existing_bytes=Path(hdf5_path).stat().st_size)

    rows = tracker.per_run_rows() if tracker.logging else iter(())
    pending = next(rows, None)
    build_s = h5_s = 0.0
    with h5_writer.staged(Path(hdf5_path), None if per_call else stage_dir, timings) as path:
        sink = _PerCallSink(path) if per_call else h5_writer.TrackingFile(path)
        with sink:
            for v in range(P):
                t = time.perf_counter()
                per_tick: Dict[int, np.ndarray] = {}
                heat: Dict[int, np.ndarray] = {}
                while pending is not None and pending[0] == v:
                    _, r, ints, w = pending
                    if flags.per_tick:
                        per_tick[r] = trk.build_per_tick(ints, w, genomes[v], tracker.conns[v],
                                                         sim.start_pos, sim.energy_capacity)
                    if flags.heat_map:
                        heat[r] = trk.build_heat_map(ints, sim.start_pos, sim.height, sim.width)
                    pending = next(rows, None)
                if tracker.logging:
                    got = len(per_tick) if flags.per_tick else len(heat)
                    if got != R:
                        raise RuntimeError(f"tracking assembled {got} of {R} runs for genome {v}")

                summary = np.zeros(R, dtype=trk.SUMMARY_DTYPE)
                summary['run_id'] = np.arange(R)
                summary['lifetime_ticks'] = lifespans[v]
                summary['foods'] = eats[v]
                summary['distance'] = distance[v]
                summary['final_energy'] = final_energy[v]
                summary['seed_noise'] = seeds.noise_seeds[v]
                summary['seed_decision'] = seeds.decision_seeds[v]

                wiring = trk.wiring_template(genomes[v], R)
                for c in range(len(tracker.conns[v])):
                    for r in range(R):
                        wiring[c][f'weight_final_run_{r:04d}'] = final_w[v, r, c]
                modulation = trk.modulation_array(genomes[v])
                eta = trk.genome_eta(genomes[v])
                tonic = trk.genome_tonic(genomes[v])
                t2 = time.perf_counter()
                build_s += t2 - t

                sink.variant_summary(v, summary)
                sink.wiring(v, wiring)
                sink.modulation(v, modulation)
                sink.eta(v, eta)
                sink.tonic_activations(v, tonic)
                if flags.per_tick:
                    for r in range(R):
                        sink.per_tick(v, r, per_tick[r])
                if flags.heat_map:
                    for r in range(R):
                        sink.heatmap(v, r, heat[r])
                h5_s += time.perf_counter() - t2
            if pending is not None:
                raise RuntimeError(f"tracking rows for genome {pending[0]}, but the "
                                   f"generation has {P} genomes")
    timings["build_s"], timings["h5_s"] = build_s, h5_s
