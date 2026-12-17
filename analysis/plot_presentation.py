#!/usr/bin/env python3
"""Presentation figures: the version waterfall and three ablations (plan_evotorch.md,
Step 34; tests/version_runs.py with configs/version_runs/presentation.yaml).

  presentation.png/.pdf        all four panels
  a_waterfall.png              (a) waterfall A, unchanged: median seconds per whole EA
                               generation per commit, speed-up vs the original
  b_compaction.png             (b) slot compaction on (0.9) vs off (0.0), n = 11 and 50
  c_compile.png                (c) torch.compile on vs off, n = 11 and 50
  d_modulation.png             (d) dense / padded / compact / compact + stable shapes, n = 50
  e_refill.png                 (e) with --refill <tests/refill_probe report> (Step 35): queue
                               with refilling vs waves without, compaction on / off; its own
                               figure only, not in the four-panel one
  presentation.csv             every number shown, for the slides

(a) uses the whole-generation time (the only measure every commit, scalar included,
shares). (b)-(d) use the tensor evaluator's own simulation time per generation, so the
mutation outside it (slow in the old commits of (d), identical in all four) does not
dilute the comparison; the whole-generation time is in the CSV too. Medians over
generations 2-4.

Checks (loud):
  - compaction never changes results: on and off must end with the same mean lifespan,
    otherwise the figure is refused;
  - the anchor (today's code, n = 11) is compared with waterfall A's "today"; a
    difference above 10% is printed as a WARNING and noted on the figure (the machine
    is not in the state it was in for the waterfall);
  - a missing or unusable job is drawn as "missing" and listed; the output folder must
    not exist or be empty;
  - a job whose machine was not free (another process used CPU cores, recorded by
    version_runs) is left out unless --include-disturbed; then it is drawn hatched, and
    the CSV's `disturbance` column says what ran beside it.

Usage
-----
    python -m analysis.plot_presentation <presentation report> \\
        --waterfall <waterfall A report> [--refill <refill report>] --out analysis/out/presentation
"""

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

import analysis.plot_versions as PV
import analysis.thesis_style as TS
from analysis.plot_neuron_scaling import INK, INK2, SERIES, SURFACE, _style

OFF = "#9AA3AE"          # the switched-off variant: neutral, today's setting keeps the series colour
ANCHOR_TOLERANCE = 0.10

# (panel, item, job providing "today's setting", job with the switch flipped)
PAIRS = {
    "compaction": [("n = 11", "anchor_n11", "compact_off_n11"),
                   ("n = 50", "compact_on_n50", "compact_off_n50")],
    "compile": [("n = 11", "anchor_n11", "compile_off_n11"),
                ("n = 50", "compact_on_n50", "compile_off_n50")],
}
MODULATION = [("mod_dense_n50", "dense\nMod tensor"),
              ("mod_padded_n50", "padded lists\n(Step 11)"),
              ("mod_compact_n50", "compact lists\n(Step 13)"),
              ("mod_compact_stable_n50", "compact + stable\nshapes (13b)")]
WATERFALL_TODAY = "wfA_7_HEAD"

# Waterfall labels corrected after review (2026-12-10); the reports keep the labels they ran
# with, so they are mapped here (configs/version_runs/waterfall_a.yaml has the new ones).
# Thesis terms, no plan step numbers (plan_evotorch.md is not part of the thesis):
# - 740a341 also replaced sum() in the modulation sum with a plain loop (most of its 1.7x);
# - b88ba9d -> 35f2840 (2026-10-09 to 10-29) bundles every later change up to the fast
#   mutation ("the later changes", thesis 4.2-P6);
# - per_child is the config value; the thesis calls it parallel mutation (Table 4.2);
# - "today" dates; the thesis says final code.
WATERFALL_LABELS = {"arctanh threshold": "arctanh threshold + modulation loop",
                    "fast mutation (and Steps 8-20)": "later changes (incl. fast mutation)",
                    "per_child mutation": "parallel mutation",
                    "today": "final code"}

# One colour per code version (analysis/thesis_style.py, shared by all thesis figures).
VERSION_COLOURS = {k: (name, colour) for k, (name, colour, _m) in TS.VERSIONS.items()}


def version_of(row, machine):
    """The version of one waterfall bar: from its commit, backend and the machine."""
    try:
        return TS.version_of(row["backend"], machine, row["commit"])
    except TS.ThesisStyleError as e:
        raise PresentationPlotError(f"{row['job']}: {e}") from e


class PresentationPlotError(ValueError):
    pass


def sim_median(job):
    """(median simulation seconds per generation, its index) or (None, None)."""
    ev = job.get("evaluator") or {}
    s = ev.get("sim_s") or []
    if not s:
        return None, None
    order = sorted(range(len(s)), key=lambda i: s[i])
    i = order[len(s) // 2]
    return s[i], i


def gen_median(job):
    return float(np.median(job["seconds"])) if job.get("seconds") else None


def load(report, waterfall, include_disturbed=False):
    machine, jobs = PV.load([report, waterfall], include_disturbed)
    return machine, {j["name"]: j for j in jobs}


def usable(jobs, name):
    j = jobs.get(name)
    return j if j is not None and j["usable"] else None


def check_compaction_identity(jobs):
    """Compaction is scheduling only: the same final mean lifespan with and without."""
    for item, on, off in PAIRS["compaction"]:
        a, b = usable(jobs, on), usable(jobs, off)
        if a and b and a["final"]["mean"] != b["final"]["mean"]:
            raise PresentationPlotError(
                f"compaction {item}: final mean lifespan {a['final']['mean']} (on) vs "
                f"{b['final']['mean']} (off); compaction must not change results")


def anchor_check(jobs):
    """(ratio anchor / waterfall today, text) or (None, text)."""
    a, w = usable(jobs, "anchor_n11"), usable(jobs, WATERFALL_TODAY)
    if not (a and w):
        return None, "anchor check not possible (anchor or waterfall 'today' missing)"
    r = gen_median(a) / gen_median(w)
    txt = (f"anchor: today's code now {gen_median(a):.2f} s/gen vs {gen_median(w):.2f} s/gen "
           f"in waterfall A (x{r:.2f})")
    return r, txt


def rows(jobs):
    """Every number in the figure, one row per bar."""
    out = []
    for r in PV.waterfall_rows(list(j for j in jobs.values() if j["group"] == "waterfall_a")):
        j = r["job"]
        out.append(dict(panel="a_waterfall", item=WATERFALL_LABELS.get(j["label"], j["label"]),
                        variant="", job=j["name"],
                        commit=j["sha"][:10], backend=j["backend"],
                        gen_median_s=r["med"], sim_median_s=None, speedup=r["vs_original"],
                        speedup_vs="original", utilisation_pct=None, compactions=None,
                        width_start=None, final_mean_lifespan=j["final"]["mean"] if j["usable"] else None,
                        disturbance=j.get("disturbance", "") if j["usable"] else ""))
    for panel, pairs in PAIRS.items():
        for item, on, off in pairs:
            key = f"{'b' if panel == 'compaction' else 'c'}_{panel}"
            r_on = _row(jobs, key, item, "on", on, None, "")
            r_off = _row(jobs, key, item, "off", off, None, "")
            # On the "off" row: how much faster today's setting ("on") is.
            r_off["speedup"] = (r_off["sim_median_s"] / r_on["sim_median_s"]
                                if r_on["sim_median_s"] and r_off["sim_median_s"] else None)
            r_off["speedup_vs"] = "on is faster by"
            out += [r_on, r_off]
    ref = sim_median(usable(jobs, MODULATION[0][0]))[0] if usable(jobs, MODULATION[0][0]) else None
    for name, label in MODULATION:
        out.append(_row(jobs, "d_modulation", label.replace("\n", " "), "", name, ref, "dense"))
    return out


def _row(jobs, panel, item, variant, name, ref, ref_name):
    j = usable(jobs, name)
    base = dict(panel=panel, item=item, variant=variant, job=name, commit=None, backend=None,
                gen_median_s=None, sim_median_s=None, speedup=None, speedup_vs=ref_name,
                utilisation_pct=None, compactions=None, width_start=None, final_mean_lifespan=None,
                disturbance="")
    if j is None:
        return base
    s, i = sim_median(j)
    ev = j["evaluator"]
    base.update(commit=j["sha"][:10], backend=j["backend"], gen_median_s=gen_median(j), sim_median_s=s,
                speedup=(ref / s if ref and s else None), utilisation_pct=ev["utilisation_pct"][i],
                compactions=ev["compactions"][i], width_start=ev["width_start"][i],
                final_mean_lifespan=j["final"]["mean"], disturbance=j.get("disturbance", ""))
    return base


REFILL_ITEMS = {"queue": "queue + refilling", "waves": "waves, no refilling"}


def refill_rows(report, include_disturbed=False):
    """Rows of panel (e) from a tests/refill_probe report: per variant the median pass.
    A disturbed variant is left out (drawn 'missing') unless include_disturbed."""
    report = Path(report)
    meta = json.loads((report / "probe.json").read_text())
    with open(report / "refill.csv", newline="") as f:
        passes = list(csv.DictReader(f))
    if {r["variant"] for r in passes} != {"A", "B", "C", "D"}:
        raise PresentationPlotError(f"{report}: refill.csv must hold variants A-D, has "
                                    f"{sorted({r['variant'] for r in passes})}")
    med = {}
    for v in "ABCD":
        rs = sorted((r for r in passes if r["variant"] == v), key=lambda r: float(r["seconds"]))
        med[v] = rs[len(rs) // 2]
    out = []
    for v, r in med.items():
        dist = r["disturbance"]
        if dist and not include_disturbed:
            print(f"  EXCLUDED refill {v}: machine not free: {dist}")
        keep = not dist or include_disturbed
        sec = float(r["seconds"]) if keep else None
        out.append(dict(panel="e_refill", item=REFILL_ITEMS[r["schedule"]],
                        variant="on" if float(r["compact_below"]) > 0 else "off", job=f"refill_{v}",
                        commit=meta["code"], backend="cuda" if meta["device"] == "cuda" else meta["device"],
                        gen_median_s=None, sim_median_s=sec, speedup=None, speedup_vs="today (A) is faster by",
                        utilisation_pct=float(r["utilisation_pct"]) if keep else None,
                        compactions=int(r["compactions"]) if keep else None,
                        width_start=int(r["width"]) if keep else None, final_mean_lifespan=None,
                        disturbance=dist if keep else "", waves=int(r["waves"])))
    a = out[0]["sim_median_s"]
    for r in out[1:]:
        r["speedup"] = r["sim_median_s"] / a if a and r["sim_median_s"] else None
    return out, meta


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------

def _hatch(r):
    """Disturbed jobs (only present with --include-disturbed): hatched."""
    return dict(hatch="///", edgecolor=SURFACE, linewidth=0) if r.get("disturbance") else {}


def _missing(ax, x):
    ax.text(x, 0.02, "missing", transform=ax.get_xaxis_transform(), ha="center", fontsize=7,
            color=INK2, rotation=90)


def draw_waterfall(ax, table, machine, thesis=False):
    """The talk panel, or with thesis=True the thesis figure: no title (it goes into the
    caption), white background, y axis capped above the tallest bar, plain tick labels."""
    wf = [r for r in table if r["panel"] == "a_waterfall"]
    used = []
    for i, r in enumerate(wf):
        if r["gen_median_s"] is None:
            _missing(ax, i)
            continue
        v = version_of(r, machine)
        used.append(v)
        ax.bar(i, r["gen_median_s"], color=VERSION_COLOURS[v][1], width=0.62, **_hatch(r))
        txt = f"{r['gen_median_s']:.3g} s" + (f"\n×{r['speedup']:.3g}" if i and r["speedup"] else "")
        ax.text(i, r["gen_median_s"] * 1.1, txt, ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(range(len(wf)))
    ax.set_xticklabels(["\n".join(textwrap.wrap(r["item"], 12, break_long_words=False)) for r in wf], fontsize=6.5)
    ax.set_ylim(top=max(r["gen_median_s"] or 1 for r in wf) * 4)
    _style(ax, "" if thesis else "(a) Version waterfall: lookup config, n = 11", "",
           "seconds per EA generation (log)")
    if thesis:
        from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
        vals = [r["gen_median_s"] for r in wf if r["gen_median_s"]]
        lo, hi = min(vals) * 0.7, max(vals) * 1.6
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator([t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
                                                 if lo <= t <= hi]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_facecolor("white")
        ax.grid(False, axis="x")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=VERSION_COLOURS[v][1], label=VERSION_COLOURS[v][0])
                       for v in VERSION_COLOURS if v in used],
              fontsize=7, frameon=False, labelcolor=INK, loc="upper right")


def draw_pairs(ax, table, panel, title, show_mechanism):
    rs = [r for r in table if r["panel"] == panel]
    items = list(dict.fromkeys(r["item"] for r in rs))
    xt = []
    for k, item in enumerate(items):
        for v, (variant, col, dx) in enumerate((("on", SERIES[1], -0.2), ("off", OFF, 0.2))):
            r = next(r for r in rs if r["item"] == item and r["variant"] == variant)
            x = k + dx
            if r["sim_median_s"] is None:
                _missing(ax, x)
                continue
            ax.bar(x, r["sim_median_s"], color=col, width=0.36, label=variant if k == 0 else None, **_hatch(r))
            txt = f"{r['sim_median_s']:.3g} s"
            if variant == "off" and r["speedup"]:
                txt += f"\non: ×{r['speedup']:.2f} faster"
            if show_mechanism:
                txt += f"\n{r['utilisation_pct']}% busy\n{r['compactions']} compactions"
            ax.text(x, r["sim_median_s"] * 1.03, txt, ha="center", va="bottom", fontsize=6.5, color=INK)
        xt.append(k)
    ax.set_xticks(xt)
    ax.set_xticklabels(items, fontsize=8)
    top = max((r["sim_median_s"] or 0) for r in rs) or 1
    ax.set_ylim(0, top * (1.55 if show_mechanism else 1.3))
    _style(ax, title, "", "simulation seconds per generation")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper left")


def draw_modulation(ax, table):
    rs = [r for r in table if r["panel"] == "d_modulation"]
    labels = dict(MODULATION)
    for i, r in enumerate(rs):
        if r["sim_median_s"] is None:
            _missing(ax, i)
            continue
        ax.bar(i, r["sim_median_s"], color=SERIES[1], width=0.6, **_hatch(r))
        txt = f"{r['sim_median_s']:.3g} s" + (f"\n×{r['speedup']:.2f}" if i and r["speedup"] else "")
        txt += f"\nwidth {r['width_start']:,}"
        ax.text(i, r["sim_median_s"] * 1.03, txt, ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(rs)))
    ax.set_xticklabels([labels[r["job"]] for r in rs], fontsize=7)
    ax.set_ylim(0, max((r["sim_median_s"] or 0) for r in rs) * 1.35 or 1)
    _style(ax, "(d) Modulation storage, n = 50 (P 260, R 100)", "", "simulation seconds per generation")


def draw_refill(ax, table, meta):
    rs = [r for r in table if r["panel"] == "e_refill"]
    for k, item in enumerate(REFILL_ITEMS.values()):
        for variant, col, dx in (("on", SERIES[1], -0.2), ("off", OFF, 0.2)):
            r = next(r for r in rs if r["item"] == item and r["variant"] == variant)
            x = k + dx
            if r["sim_median_s"] is None:
                _missing(ax, x)
                continue
            ax.bar(x, r["sim_median_s"], color=col, width=0.36, **_hatch(r),
                   label=f"compaction {variant}" if k == 0 else None)
            txt = f"{r['sim_median_s']:.3g} s"
            if r["speedup"]:
                txt += f"\ntoday ×{r['speedup']:.2f} faster"
            txt += f"\n{r['utilisation_pct']:.0f}% busy\n{r['waves']} wave{'s' if r['waves'] != 1 else ''}"
            ax.text(x, r["sim_median_s"] * 1.03, txt, ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(REFILL_ITEMS.values()), fontsize=8)
    ax.set_ylim(0, max((r["sim_median_s"] or 0) for r in rs) * 1.5 or 1)
    _style(ax, f"(e) Slot refilling and compaction, n = {meta['n']} (P {meta['P']}, R {meta['R']}, "
               f"width {meta['width']:,})", "", "seconds per generation (simulation)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper left")


def footnote(machine, anchor_txt, warn, disturbed=False):
    return (f"{machine}. One run per job, 5 generations, medians of generations 2-4. (a) whole EA generation; "
            f"(b)-(d) the tensor evaluator's simulation time. (d): consecutive commits from 2026-10, older than "
            f"fast mutation and the compile warm-up, so comparable with each other only; 'width' = runs in "
            f"flight at once. {anchor_txt}." + (" WARNING: the machine differs from the waterfall run by more "
                                                "than 10%." if warn else "")
            + (" Hatched: another process used CPU cores during that job (see the CSV's disturbance column)."
               if disturbed else "") + " Data: presentation.csv.")


def waterfall_caption(table, machine):
    """Measurement details for the thesis caption (the figure itself has no footer)."""
    wf = [r for r in table if r["panel"] == "a_waterfall"]
    return ("Runtime per EA generation of each code version, lookup config (n = 11 neurons, 260 genomes x "
            "300 runs, elite 10), log scale; x: speed-up over the original code. Machine: "
            f"{TS.threads(machine)}. One run per commit, 5 generations each; "
            "a bar is the median of generations 2-4 (generation 1 includes start-up and, on the GPU, "
            "compilation). "
            f"Commits: {', '.join(r['commit'][:7] for r in wf)}.")


def draw(table, machine, anchor_txt, warn, out, refill_meta=None):
    disturbed = any(r.get("disturbance") for r in table)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("a_waterfall", lambda ax: draw_waterfall(ax, table, machine)),
              ("b_compaction", lambda ax: draw_pairs(ax, table, "b_compaction",
                                                     "(b) Slot compaction on (0.9) vs off", True)),
              ("c_compile", lambda ax: draw_pairs(ax, table, "c_compile", "(c) torch.compile on vs off", False)),
              ("d_modulation", lambda ax: draw_modulation(ax, table))]
    written = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor=SURFACE)
    for ax, (_n, fn) in zip(axes.flat, panels):
        fn(ax)
    fig.suptitle("Where the speed-up comes from (RTX 3070)", x=0.01, ha="left", fontsize=12, color=INK,
                 fontweight="bold")
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(footnote(machine, anchor_txt, warn, disturbed), 210)), fontsize=6.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"presentation.{ext}", dpi=200, facecolor=SURFACE)
        written.append(out / f"presentation.{ext}")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor="white")
    draw_waterfall(ax, table, machine, thesis=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"waterfall_thesis.{ext}", dpi=200, facecolor="white")
        written.append(out / f"waterfall_thesis.{ext}")
    plt.close(fig)
    (out / "waterfall_thesis_caption.txt").write_text(waterfall_caption(table, machine) + "\n")
    written.append(out / "waterfall_thesis_caption.txt")
    if refill_meta is not None:
        panels.append(("e_refill", lambda ax: draw_refill(ax, table, refill_meta)))
    for name, fn in panels:
        fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
        fn(ax)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=200, facecolor=SURFACE)
        written.append(out / f"{name}.png")
        plt.close(fig)
    return written


def write_csv(table, out):
    fields = list(dict.fromkeys(k for r in table for k in r))
    with open(out / "presentation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in table:
            w.writerow({k: ("" if r.get(k) is None else (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]))
                        for k in fields})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report", help="the presentation version-runs report")
    ap.add_argument("--waterfall", required=True, help="the waterfall A version-runs report")
    ap.add_argument("--out", required=True)
    ap.add_argument("--refill", default=None, help="a tests/refill_probe report: adds panel (e)")
    ap.add_argument("--include-disturbed", action="store_true",
                    help="keep jobs during which another process used CPU cores (drawn hatched)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise PresentationPlotError(f"{out} exists and is not empty; choose a new folder")
    machine, jobs = load(a.report, a.waterfall, a.include_disturbed)
    check_compaction_identity(jobs)
    ratio, anchor_txt = anchor_check(jobs)
    warn = ratio is not None and abs(ratio - 1) > ANCHOR_TOLERANCE
    if warn:
        print(f"WARNING: {anchor_txt}")
    table = rows(jobs)
    refill_meta = None
    if a.refill:
        refill, refill_meta = refill_rows(a.refill, a.include_disturbed)
        table += refill
    missing = [r["job"] for r in table if r["panel"] != "a_waterfall" and r["sim_median_s"] is None]
    if missing:
        print(f"MISSING (drawn as 'missing'): {', '.join(dict.fromkeys(missing))}")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(table, out)
    written = draw(table, machine, anchor_txt, warn, out, refill_meta)
    print(machine)
    print(anchor_txt)
    for r in table:
        v = r["gen_median_s"] if r["panel"] == "a_waterfall" else r["sim_median_s"]
        print(f"  {r['panel']:13s} {r['item'][:34]:34s} {r['variant']:4s} "
              + (f"{v:8.2f} s" if v else "  missing")
              + (f"  x{r['speedup']:.2f} vs {r['speedup_vs']}" if r["speedup"] else ""))
    print("written: " + ", ".join(str(p) for p in written) + f", {out / 'presentation.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (PresentationPlotError, PV.VersionPlotError) as e:
        sys.exit(f"ERROR: {e}")
