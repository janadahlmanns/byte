"""One style for the thesis figures (plan_evotorch.md, Step 37).

Every thesis figure takes its version names, colours and markers from VERSIONS, and its
look from the helpers here:
  - white background, no title and no footer: both go into the caption, which each
    figure writes next to itself as <name>_caption.txt;
  - one colour AND one marker per version (blue and magenta are hard to tell apart with
    red-green colour blindness), lines LINE_W pt and markers MARKER pt wide;
  - plain log ticks: 1-2-5 per decade, printed as plain numbers (10k / 1M for large ones);
  - horizontal grid only, left and bottom spines.
"""

from pathlib import Path

# key -> (legend name, colour, marker). The original code has no marker: it appears only
# as a bar (the waterfall), never as a line.
VERSIONS = {
    "original": ("Original code", "#8A94A6", None),
    "optimized_cpu": ("Optimized CPU code", "#2A5DB0", "o"),
    "tensor_cpu": ("Tensor code (CPU)", "#C04F8F", "s"),
    "gpu_consumer": ("GPU, consumer (RTX 3070)", "#1FA9C9", "^"),
    "gpu_hpc": ("GPU, HPC (A100)", "#E8A33D", "D"),
}
ORIGINAL_COMMIT = "8e17e694c7"
LINE_W = 2.0        # pt; > 2 px at 200 dpi
MARKER = 8.0        # pt; > 8 px at 200 dpi
INK, INK2, GRID = "#000000", "#4d4d4d", "#dddddd"
DPI = 200


class ThesisStyleError(ValueError):
    pass


def version_of(backend, machine, commit=None):
    """The version a run belongs to, from its backend and the machine it ran on (and, for
    the scalar code, its commit when known: only 8e17e694c7 is the original code)."""
    if backend == "scalar":
        return "original" if commit and str(commit).startswith(ORIGINAL_COMMIT) else "optimized_cpu"
    if backend == "cpu":
        return "tensor_cpu"
    if backend == "cuda":
        if "A100" in machine:
            return "gpu_hpc"
        if "RTX 3070" in machine:
            return "gpu_consumer"
        raise ThesisStyleError(f"no thesis version for a CUDA run on {machine!r}")
    raise ThesisStyleError(f"unknown backend {backend!r}")


def threads(machine):
    """Report machine strings count logical CPUs ("(20 cores)" in older outputs): the thesis
    says threads. Host names (" — cip7b2, ...") are dropped."""
    return machine.split(" — ")[0].replace(" cores)", " threads)")


def log_ticks(lo, hi):
    """1-2-5 per decade between lo and hi; decades only when that gives more than 9 ticks."""
    import math
    if not (0 < lo < hi):
        raise ThesisStyleError(f"log axis needs 0 < lo < hi, got {lo}, {hi}")
    ticks = [m * 10 ** e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
             for m in (1, 2, 5)]
    ticks = [t for t in ticks if lo <= t <= hi]
    if len(ticks) > 9:
        ticks = [t for t in ticks if f"{t:.0e}"[0] == "1"]
    return ticks


def plain(v, short=False):
    """A tick label without exponent notation: 0.5, 20, 19,200; 2M always; with short=True
    (an axis reaching 100,000) also 10k, 100k, so one axis never mixes the two styles."""
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= (1e4 if short else 1e5):
        return f"{v / 1e3:g}k"
    return f"{v:,g}"


def plain_log(ax, which, lo, hi, ticks=None):
    """Log scale with plain tick labels on one axis (which = "x" or "y") of an Axes."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    getattr(ax, f"set_{which}scale")("log")
    getattr(ax, f"set_{which}lim")(lo, hi)
    a = ax.xaxis if which == "x" else ax.yaxis
    ticks = ticks if ticks is not None else log_ticks(lo, hi)
    short = max(ticks) >= 1e5
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: plain(v, short)))
    a.set_minor_locator(NullLocator())


def thesis_axes(ax, xlabel, ylabel, panel=None):
    """White axes, no title; `panel` ("a", "b") is printed small in the top-left corner."""
    ax.set_facecolor("white")
    ax.set_xlabel(xlabel, color=INK, fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.grid(False, axis="x")
    ax.tick_params(colors=INK, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    if panel:
        ax.text(-0.02, 1.02, f"({panel})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=11, fontweight="bold", color=INK)


def series_style(key, hollow=False):
    """Keyword arguments for ax.plot / ax.errorbar of one version."""
    _name, colour, marker = VERSIONS[key]
    return dict(color=colour, marker=marker, linewidth=LINE_W, markersize=MARKER,
                markerfacecolor="white" if hollow else colour, markeredgecolor=colour,
                markeredgewidth=1.6)


def save(fig, out, name, caption):
    """name.png (DPI) + name.pdf, white, and name_caption.txt. Refuses existing files."""
    out = Path(out)
    files = [out / f"{name}.png", out / f"{name}.pdf", out / f"{name}_caption.txt"]
    for f in files:
        if f.exists():
            raise ThesisStyleError(f"{f} exists; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(files[0], dpi=DPI, facecolor="white")
    fig.savefig(files[1], facecolor="white")
    files[2].write_text(caption.strip() + "\n")
    return files
