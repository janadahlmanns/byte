#!/usr/bin/env python3
"""A plain table as PNG, for slides: white background, black text, three horizontal
rules (top, below the header, bottom), no fills, no colours. Emphasis is bold only.

Input: a CSV file whose first row is the header. Column widths follow the longest text
in each column (measured, not guessed). Optional: rows to set in bold, right-aligned
columns, a footnote.

Usage
-----
    python -m analysis.plot_table table.csv --out analysis/out/<new folder>/table.png \\
        [--bold-rows 0,3] [--right 2] [--note "Source: ..."]
"""

import argparse
import csv
import sys
import textwrap
from pathlib import Path

FONT = 10.5        # pt
ROW_H = 0.34       # inches
COL_GAP = 0.35     # inches between columns
PAD = 0.25         # inches around the table


class TableError(ValueError):
    pass


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f)]
    if len(rows) < 2:
        raise TableError(f"{path}: needs a header and at least one row")
    width = len(rows[0])
    bad = [i for i, r in enumerate(rows) if len(r) != width]
    if bad:
        raise TableError(f"{path}: rows {bad} do not have {width} cells")
    return rows[0], rows[1:]


def draw(header, rows, out, bold_rows=(), right=(), note=""):
    """Write the PNG; returns its path. bold_rows / right: 0-based row / column indices."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if any(not 0 <= i < len(rows) for i in bold_rows):
        raise TableError(f"bold rows {sorted(bold_rows)} outside 0..{len(rows) - 1}")
    if any(not 0 <= j < len(header) for j in right):
        raise TableError(f"right-aligned columns {sorted(right)} outside 0..{len(header) - 1}")

    # measure every cell (bold where it will be bold) to size the columns
    probe = plt.figure()
    rend = probe.canvas.get_renderer()

    def w_in(text, bold):
        t = probe.text(0, 0, text, fontsize=FONT, fontweight="bold" if bold else "normal")
        w = t.get_window_extent(renderer=rend).width / probe.dpi
        t.remove()
        return w
    widths = [max([w_in(header[j], True)] + [w_in(r[j], i in bold_rows) for i, r in enumerate(rows)])
              for j in range(len(header))]
    plt.close(probe)

    table_w = sum(widths) + COL_GAP * (len(widths) - 1)
    width = PAD + table_w + PAD
    foot = textwrap.wrap(note, max(40, int(width * 15))) if note else []
    table_h = ROW_H * (len(rows) + 1)
    height = PAD + table_h + (0.2 + 0.16 * len(foot) if foot else 0) + PAD
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    x0, x1 = PAD, PAD + table_w
    lefts, x = [], x0
    for w in widths:
        lefts.append(x)
        x += w + COL_GAP

    def cell(j, y, text, bold):
        r = j in right
        ax.text(lefts[j] + (widths[j] if r else 0), y, text, va="center", ha="right" if r else "left",
                fontsize=FONT, fontweight="bold" if bold else "normal", color="black")
    rule = dict(color="black", solid_capstyle="butt")
    ax.plot([x0, x1], [PAD, PAD], lw=1.2, **rule)
    for j, h in enumerate(header):
        cell(j, PAD + ROW_H / 2, h, True)
    ax.plot([x0, x1], [PAD + ROW_H, PAD + ROW_H], lw=0.8, **rule)
    for i, r in enumerate(rows):
        for j, text in enumerate(r):
            cell(j, PAD + ROW_H * (i + 1.5), text, i in bold_rows)
    ax.plot([x0, x1], [PAD + table_h, PAD + table_h], lw=1.2, **rule)
    if foot:
        ax.text(x0, PAD + table_h + 0.2, "\n".join(foot), va="top", fontsize=8, color="black", linespacing=1.35)
    out = Path(out)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


def indices(spec):
    return tuple(int(v) for v in spec.split(",")) if spec else ()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--out", required=True, help="the PNG; its folder must be new or empty")
    ap.add_argument("--bold-rows", default="", help="0-based row indices, comma-separated")
    ap.add_argument("--right", default="", help="0-based column indices to right-align")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise TableError(f"{out} exists; choose a new file")
    header, rows = read(a.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"written: {draw(header, rows, out, indices(a.bold_rows), indices(a.right), a.note)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except TableError as e:
        sys.exit(f"ERROR: {e}")
