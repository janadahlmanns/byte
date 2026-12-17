#!/bin/bash
# py-spy profiles of the ORIGINAL scalar code (commit 8e17e694c7): lookup and random genomes.
#
# The script that produced the presentation profile (2026-12-03, analysis/out/profile_random_bold/,
# via analysis/plot_profile.py), kept here so it can be rerun. Unchanged in what it measures:
#   - configs: configs/experiments/ea_from_lookup.yaml and ea_from_random.yaml OF THAT COMMIT,
#     reduced to 32 genomes x 300 runs x 2 generations, elite 1, all tracking and viz off
#     (written into the worktree as profile_lookup.yaml / profile_random.yaml, and copied to OUT)
#   - the normal process pool, profiled with --subprocesses
#   - 20 samples/s per process, --nonblocking (at 100/s py-spy fell behind with ~10 workers)
#   - speedscope format: open at https://www.speedscope.app (runs locally in the browser)
# Needs sudo (py-spy on macOS). "n" answers run_ea's closing plot question.
#
# Usage (from the repo root):
#   analysis/profiling/pyspy_original.sh <out_dir> <worktree_dir>
#     out_dir       new folder for the profiles (refused if it exists)
#     worktree_dir  git worktree at 8e17e694c7; created if it does not exist, refused if it is
#                   at another commit
# Then: python -m analysis.plot_profile random=<out_dir>/pyspy_profile_random.json --out analysis/out/<new folder>
set -e
[ $# -eq 2 ] || { echo "usage: $0 <out_dir> <worktree_dir>"; exit 1; }
COMMIT=8e17e694c7
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$1"
WT="$2"
PY="$REPO/pyenv/bin/python"
SPY="$REPO/pyenv/bin/py-spy"
[ -x "$PY" ] && [ -x "$SPY" ] || { echo "missing $PY or $SPY"; exit 1; }
[ ! -e "$OUT" ] || { echo "$OUT exists; choose a new folder"; exit 1; }

if [ ! -e "$WT" ]; then
  git -C "$REPO" worktree prune
  git -C "$REPO" worktree add --detach "$WT" "$COMMIT"
fi
[ "$(git -C "$WT" rev-parse --short=10 HEAD)" = "$COMMIT" ] || { echo "$WT is not at $COMMIT"; exit 1; }
WT="$(cd "$WT" && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

"$PY" - "$WT" "$OUT" <<'EOF'
import sys, yaml
wt, out = sys.argv[1], sys.argv[2]
for name, base in (("profile_lookup", "ea_from_lookup"), ("profile_random", "ea_from_random")):
    cfg = yaml.safe_load(open(f"{wt}/configs/experiments/{base}.yaml"))
    e = cfg["experiment"]
    e["population_size"] = 32; e["n_runs"] = 300
    e["evolutionary_algorithm"]["num_generations"] = 2; e["evolutionary_algorithm"]["elite_size"] = 1
    e["output_folder"] = f"{out}/ea_out/"; e["simulation_name"] = name
    for k in ("enable_per_run_tracking", "enable_per_tick_tracking", "enable_heat_map_tracking",
              "viz_enabled", "viz_brain_enabled"):
        if k in e:
            e[k] = False
    for path in (f"{wt}/configs/experiments/{name}.yaml", f"{out}/{name}.yaml"):
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
    print(f"{name}: n = {cfg['brain']['n_neurons']}, P = {e['population_size']}, R = {e['n_runs']}")
EOF

cd "$WT"
for c in profile_lookup profile_random; do
  echo "=== $c   ($(date '+%F %T'))"
  echo n | sudo env PYTHONPATH="$WT" "$SPY" record --subprocesses --rate 20 --nonblocking --format speedscope \
      -o "$OUT/pyspy_$c.json" -- "$PY" -m simulate.run_ea --config "$c"
done
sudo chown -R "$(id -un)" "$OUT"
{ echo "commit $COMMIT"; echo "finished $(date '+%F %T')"; "$SPY" --version; uname -a
  sysctl -n machdep.cpu.brand_string 2>/dev/null || true; } > "$OUT/system.txt"
ls -la "$OUT"/pyspy_*.json
