#!/usr/bin/env python3
"""Where the ORIGINAL code's time goes: a table (PNG + CSV) from py-spy profiles.

Reads py-spy speedscope files (`py-spy record --subprocesses --format speedscope`) of
the scalar simulator at commit 8e17e694c7 and groups the samples by function and, where
it matters, by source line of `mvb/brains/decisionmaking_plasticity.py` at that commit
(e.g. the modulation sum is lines 123-124, its np.tanh line 125). Those line numbers
are checked: a profile whose `Connection.update` frames do not sit on the expected
lines is refused, since it is then not the original code.

Base (100%): the worker processes' samples inside `run_variant_worker` -- the time spent
evaluating genomes. Shares of nested rows are of that same base. One column per
profile.

Usage
-----
    python -m analysis.plot_profile lookup=<pyspy_lookup.json> random=<pyspy_random.json> \\
        --out analysis/out/profile_original
"""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

DM = "mvb/brains/decisionmaking_plasticity.py"
BASE = "run_variant_worker"

# (label, indent, predicate on (function name, file relative to the repo, line))
ROWS = [
    ("Simulating worms (simulate_run)", 0, lambda n, f, l: n == "simulate_run"),
    ("Decision loop (decide)", 1, lambda n, f, l: n == "decide" and f == DM),
    ("Neuron update (input sum + threshold)", 2, lambda n, f, l: n == "update" and f == DM and 57 <= l <= 70),
    ("Connection.propagate (w x activity x reliability)", 3, lambda n, f, l: n == "propagate" and f == DM),
    ("Noise draw (rng.normal)", 3, lambda n, f, l: n == "compute_input" and f == DM and l == 62),
    ("np.tanh threshold", 3, lambda n, f, l: n == "update" and f == DM and l == 67),
    ("Plasticity (Connection.update)", 2, lambda n, f, l: n == "update" and f == DM and 94 <= l <= 136),
    ("Modulation sum (sum over modulators)", 3, lambda n, f, l: f == DM and l in (123, 124)),
    ("np.tanh of the modulation sum", 3, lambda n, f, l: n == "update" and f == DM and l == 125),
    ("Checks: weight zero, no modulators", 3, lambda n, f, l: n == "update" and f == DM and 111 <= l <= 120),
    ("Plasticity formula", 3, lambda n, f, l: n == "update" and f == DM and 127 <= l <= 136),
    ("Commit (neurons + connections)", 2, lambda n, f, l: n == "commit" and f == DM),
    ("Decision bookkeeping (output state, stability)", 2,
     lambda n, f, l: f == DM and n in ("_get_output_state", "_get_candidate_neurons", "_check_candidate_stability",
                                       "_stable_outputs_to_decision", "_calculate_warmup_and_max_ticks")),
    ("Per-tick tracking (record, get_connection_weight)", 1,
     lambda n, f, l: n == "record" or n == "get_connection_weight"),
    ("World, senses, feeding", 1, lambda n, f, l: f in ("mvb/world.py", "mvb/sensory.py", "mvb/feeding.py",
                                                       "mvb/acting.py")),
    ("Brain construction (init_brain)", 1, lambda n, f, l: n == "init_brain" and f == DM),
]
# The original's Connection.update: its modulation sum must be on line 123.
SIGNATURE = ("update", DM, 123)


class ProfileTableError(ValueError):
    pass


def _key(frame):
    # Repo-relative path, whatever folder the checkout or worktree lives in: everything
    # from the last "/mvb/" on (the simulator's package), e.g. ".../anything/mvb/world.py"
    # -> "mvb/world.py". Other files (stdlib, numpy) keep their path; rows match those by
    # function name only.
    f = (frame.get("file") or "").replace("\\", "/")
    if "/mvb/" in f:
        f = "mvb/" + f.rsplit("/mvb/", 1)[1]
    return frame.get("name", ""), f, int(frame.get("line") or 0)


def shares(path):
    """speedscope file -> ({row label: share of the base}, base seconds, n processes)."""
    d = json.loads(Path(path).read_text())
    keys = [_key(fr) for fr in d["shared"]["frames"]]
    if not any(k == SIGNATURE for k in keys):
        raise ProfileTableError(f"{path}: no Connection.update frame at {DM}:123 -- not a profile of the "
                                f"original code (8e17e694c7), or the line numbers moved")
    match = [[i for i, k in enumerate(keys) if fn(*k)] for _l, _i, fn in ROWS]
    match = [set(m) for m in match]
    base_ids = {i for i, k in enumerate(keys) if k[0] == BASE}
    base, acc, procs = 0.0, collections.Counter(), set()
    for prof in d["profiles"]:
        samples = prof["samples"]
        weights = prof.get("weights") or [1.0] * len(samples)
        for s, w in zip(samples, weights):
            ss = set(s)
            if not ss & base_ids:
                continue
            base += w
            procs.add(prof["name"].split(" Thread")[0])
            for r, m in enumerate(match):
                if ss & m:
                    acc[r] += w
    if base == 0:
        raise ProfileTableError(f"{path}: no samples inside {BASE} (was --subprocesses given?)")
    return {ROWS[r][0]: acc[r] / base for r in range(len(ROWS))}, base, len(procs)


# The rows the PNG shows (the CSV has all ROWS): (label in ROWS, nesting level in the PNG).
TABLE_ROWS = [
    ("Decision loop (decide)", 0),
    ("Neuron update (input sum + threshold)", 1),
    ("Connection.propagate (w x activity x reliability)", 2),
    ("Noise draw (rng.normal)", 2),
    ("np.tanh threshold", 2),
    ("Plasticity (Connection.update)", 1),
    ("Modulation sum (sum over modulators)", 2),
    ("np.tanh of the modulation sum", 2),
    ("Plasticity formula", 2),
    ("Checks: weight zero, no modulators", 2),
    ("Commit (neurons + connections)", 1),
    ("Decision bookkeeping (output state, stability)", 1),
    ("World, senses, feeding", 0),
    ("Brain construction (init_brain)", 0),
]


def draw(cols, meta, note, out, highlight=()):
    """A plain black-and-white table: white background, black text, three horizontal
    rules (top, below the header, bottom), nested rows marked with an arrow."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(cols)
    row_h, label_w, col_w, pad = 0.34, 5.2, 1.7, 0.25
    width = pad + label_w + col_w * len(names) + pad
    foot = textwrap.wrap(note, int(width * 14))
    table_h = row_h * (len(TABLE_ROWS) + 1)
    height = pad + table_h + 0.2 + 0.16 * len(foot) + pad
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    x0, x1 = pad, width - pad
    xv = [pad + label_w + col_w * (k + 1) for k in range(len(names))]
    rule = dict(color="black", solid_capstyle="butt")
    unknown = set(highlight) - {label for label, _lv in TABLE_ROWS}
    if unknown:
        raise ProfileTableError(f"--highlight: not a row of the table: {sorted(unknown)}")
    ax.plot([x0, x1], [pad, pad], lw=1.2, **rule)
    y = pad + row_h / 2
    ax.text(x0, y, "Part of the original code", va="center", fontsize=10.5, fontweight="bold", color="black")
    for k, c in enumerate(names):
        ax.text(xv[k], y, c, va="center", ha="right", fontsize=10.5, fontweight="bold", color="black")
    ax.plot([x0, x1], [pad + row_h, pad + row_h], lw=0.8, **rule)
    for r, (label, level) in enumerate(TABLE_ROWS):
        y = pad + row_h * (r + 1.5)
        text = ("    " * (level - 1) + "\u21b3 " if level else "") + label
        weight = "bold" if level == 0 or label in highlight else "normal"
        ax.text(x0 + 0.05, y, text, va="center", fontsize=10.5, fontweight=weight, color="black")
        for k, c in enumerate(names):
            ax.text(xv[k], y, f"{100 * cols[c][label]:.1f}%", va="center", ha="right", fontsize=10.5,
                    fontweight=weight, color="black")
    ax.plot([x0, x1], [pad + table_h, pad + table_h], lw=1.2, **rule)
    ax.text(x0, pad + table_h + 0.2, "\n".join(foot), va="top", fontsize=8, color="black", linespacing=1.35)
    fig.savefig(out / "profile_original.png", dpi=220, facecolor="white")
    plt.close(fig)
    return out / "profile_original.png"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("profiles", nargs="+", help="label=path/to/speedscope.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--highlight", nargs="*", default=(), metavar="ROW",
                    help="table rows to highlight in bold (exact labels), e.g. the modulation sum")
    ap.add_argument("--note", default="", help="the footnote, replacing the generic one (say what was "
                                               "profiled and how)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise ProfileTableError(f"{out} exists and is not empty; choose a new folder")
    unknown = set(a.highlight) - {label for label, _lv in TABLE_ROWS}
    if unknown:                         # before anything is written
        raise ProfileTableError(f"--highlight: not a row of the table: {sorted(unknown)}")
    cols, meta = {}, {}
    for spec in a.profiles:
        if "=" not in spec:
            raise ProfileTableError(f"{spec!r}: give label=path")
        label, path = spec.split("=", 1)
        cols[label], base, procs = shares(path)
        meta[label] = dict(base=base, procs=procs, file=path)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "profile_original.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "indent"] + list(cols))
        for label, ind, _f in ROWS:
            w.writerow([label, ind] + [f"{100 * cols[c][label]:.2f}" for c in cols])
    (out / "profile_original.json").write_text(json.dumps(meta, indent=1))
    # --note replaces the generic footnote (it then has to say what was profiled and how).
    note = a.note or ("Share of the worker processes' time evaluating genomes (py-spy, --subprocesses); "
                      "indented rows are parts of the row above, as shares of the same total. "
                      + "; ".join(f"{c}: {m['base']:.0f} s of samples in {m['procs']} processes"
                                  for c, m in meta.items()) + ".")
    png = draw(cols, meta, note, out, tuple(a.highlight))
    for label, ind, _f in ROWS:
        print("  " * ind + f"{label:52s}" + "".join(f"{100 * cols[c][label]:7.1f}%" for c in cols))
    print(f"written: {png}, {out / 'profile_original.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ProfileTableError as e:
        sys.exit(f"ERROR: {e}")
