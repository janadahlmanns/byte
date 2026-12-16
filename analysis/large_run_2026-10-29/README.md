# Large EA run, 2026-10-29 (university PC, RTX 3070)

`ea_from_random_large_tensor_cuda`: 1000 genomes x 300 runs, 50 neurons, 150 generations planned.
Code 35f28400c8 (compile fix, Step 18 + fast mutation, Step 21), started 20:37:14 through
`simulate.run_selected`. Values up to the Gen 33 save (23:47:36), from the run log the user pasted.

- `run_log.txt`: the log as pasted
- `generations.csv`: one row per generation, parsed from it
  - `evaluator_s`: simulation time
  - `wall_s`: time between two saves
  - `ea_s` = `wall_s` - `evaluator_s`
  - `mean_lifespan` = run-ticks / 300,000
  - `fit_*`: the Gen line's statistics
- `summary.json`: the derived numbers below

## Findings (gens 2-32)

- **Wall time per generation: 352.7 s on average**, growing with lifespan: 321 s at Gen 3,
  ~371 s over the last 10. The simulation cost is constant per worm-tick: median 35.51 us,
  35.46 over the last 10. Time grows only because the worms live longer: mean lifespan
  27.7 at gen 2, 34.8 at gen 32 (+0.148 per generation over gens 10-32).
- **EA per generation: 15.8 s** (14.8-17.6), down from ~95 s before Step 21.
- **Generations where a worm reached the 2,000-tick cap** (23, 26, 27, 30, 32; one ran
  2,528 iterations):
  - twice the iterations, but only ~5% more time (35.98 vs 35.50 us per worm-tick);
  - the long tail runs with a nearly empty batch, at 150-190 ms instead of ~285 ms per
    iteration.
- **Results reproduce:** gens 0-6 have the same run-ticks and Gen-line statistics as the
  2026-10-20 run.

## Projection for all 150 generations (not measured)

33 generations took 11,422 s (3.2 h). The remaining 117:

| assumption | total |
|---|---|
| wall time stays at the last 10 generations' 371 s | 15.2 h |
| lifespan keeps its linear trend (+0.148 per generation) | **18.7 h** |
| mean lifespan 45 from now on | 19.2 h |
| mean lifespan 65 from now on | 26.2 h |

Earlier projections for this config: 26.5-55.9 h (2026-10-15, Step 13b) and
19.7-39.8 h (2026-10-20, Step 18).
