"""One visual language for every RPOD figure (standard dashboard figures and scenario plots).

Quiet, print-like figures: white axes, a light grid, left and bottom spines only, one solid blue
trajectory, burns as small open circles, start / end / target as plain dark markers labelled in
place, constraint geometry as a translucent region with its label beside it, legends without a
frame and only for what needs one, time in orbits.

Colors are assigned by role, not per plot, so the same thing looks the same everywhere: the
trajectory is always blue, forbidden regions and limits red, allowed regions (cones, keep-in
zones, waypoint balls) green, time windows grey.

Use from plotting code:
    from runtime_rpod.Plotting import style as S      (or: from Plotting import style as S)
    fig, ax = S.figure()                              # a dashboard-sized figure
    ax.plot(t_orbits, metric, color=S.TRAJECTORY)
    S.limit_line(ax, 20.0, label="keep-out 20 m", keep_out=True)
    S.finish(ax, "Range to target", xlabel="Time (orbits)", ylabel="Range (m)")
"""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# Surfaces and ink
FIG_BG = "#ffffff"
SURFACE = "#ffffff"
INK = "#1f1f1f"
INK2 = "#555555"
MUTED = "#8a8a8a"
GRID = "#e6e4de"
SPINE = "#8a8a8a"

# Roles
TRAJECTORY = "#1f5fa8"     # the solution trajectory / main metric
BURN = TRAJECTORY          # open circles on the trajectory
START = "#333333"          # dark circle
GOAL = "#333333"           # dark square
TARGET = "#111111"         # black star at the origin
KEEP_OUT = "#c0392b"       # forbidden regions and their limits (filled, dashed edge)
ALLOWED = "#2a9d78"        # cones, keep-in regions, waypoint balls (light fill, solid edge)
LIMIT = KEEP_OUT           # thresholds (dashed)
WINDOW = "#9a9a9a"         # active time windows (light shading)
TIME_LINE = MUTED          # vertical time markers (dotted)
VIOLATION = KEEP_OUT       # shading where a constraint is violated
ITERATION = "#9bb8dc"      # earlier SCP iterates (the final one uses TRAJECTORY)

# Categorical series for component plots (R, T, N; six ROE components)
SERIES = ["#1f5fa8", "#e07b39", "#2a9d78", "#7b5ea7", "#c0392b", "#8a8a8a", "#d4a017", "#4a3aa7"]
RTN = SERIES[:3]
ROE = SERIES[:6]

# Blue sequential ramp: early -> late (SCP iterations)
BLUE_RAMP = ["#c6d8ee", "#a9c3e4", "#8daedb", "#7199d1", "#5584c6", "#3d70b9", "#2b5fa9", "#1f5fa8", "#153f75"]
SEQUENTIAL = LinearSegmentedColormap.from_list("rpod_blue", BLUE_RAMP)
FINAL_ITERATION = "#153f75"

# Fill alphas
REGION_ALPHA = 0.16
WINDOW_ALPHA = 0.12

# Dashboard figure sizes (inches). Saved at 150 dpi: a plane figure is ~975 x 750 px.
PLANE_SIZE = (6.5, 5.0)
WIDE_SIZE = (6.5, 3.6)
SMALL_MULTIPLES_SIZE = (9.0, 5.0)


def apply():
    """Set matplotlib defaults for RPOD figures (call once before plotting)."""
    mpl.rcParams.update({
        "figure.facecolor": FIG_BG,
        "savefig.facecolor": FIG_BG,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 8,
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 1.0,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.handlelength": 1.8,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "font.family": ["DejaVu Sans", "Segoe UI", "sans-serif"],
        "figure.titlesize": 12,
        "figure.titleweight": "bold",
        "text.color": INK,
        "image.cmap": "rpod_blue",
        "pdf.fonttype": 42,
    })
    if "rpod_blue" not in mpl.colormaps:
        mpl.colormaps.register(SEQUENTIAL)


# --- figure helpers -----------------------------------------------------------------------

def figure(size=WIDE_SIZE):
    """A dashboard-sized figure with one axes."""
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=size)


def finish(ax, title=None, xlabel=None, ylabel=None):
    """Title, labels, spines and grid in the house style."""
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plane(ax, xlabel, ylabel, min_ratio=0.35):
    """Equal scales for a position plane, but never a thin strip: the short axis spans at least
    min_ratio of the long one. Call after the data are drawn."""
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs, ys = x1 - x0, y1 - y0
    if ys < min_ratio * xs:
        yc, half = 0.5 * (y0 + y1), 0.5 * min_ratio * xs
        ax.set_ylim(yc - half, yc + half)
    elif xs < min_ratio * ys:
        xc, half = 0.5 * (x0 + x1), 0.5 * min_ratio * ys
        ax.set_xlim(xc - half, xc + half)
    ax.set_aspect("equal", adjustable="datalim")
    finish(ax, xlabel=xlabel, ylabel=ylabel)


# --- markers and annotations ----------------------------------------------------------------

def start_marker(ax, *coords, label=None, size=34, **kw):
    return ax.scatter(*coords, marker="o", s=size, color=START, zorder=20, label=label, **kw)


def goal_marker(ax, *coords, label=None, size=34, **kw):
    return ax.scatter(*coords, marker="s", s=size, color=GOAL, zorder=20, label=label, **kw)


def target_marker(ax, *coords, label=None, size=80, **kw):
    return ax.scatter(*coords, marker="*", s=size, color=TARGET, zorder=21, label=label, **kw)


def burn_markers(ax, x, y, label="Burn", size=16):
    """Open circles where burns happen (x, y already filtered to the burn nodes)."""
    return ax.scatter(x, y, s=size, marker="o", facecolor="white", edgecolor=BURN, linewidth=0.9, zorder=19, label=label)


def label_point(ax, xy, text, dy=-11, dx=0, color=INK2, ha="center", va="top", fontsize=8):
    """Short text next to a marker, in points offset from it."""
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize, color=color, zorder=30)


def label_region(ax, xy, text, color, dx=0, dy=5, fontsize=8, ha="center", va="bottom"):
    """Label a region just outside its edge (xy is a point on the edge; the default sits above it)."""
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize, color=color, zorder=30)


def shade_window(ax, t0, t1, label=None):
    return ax.axvspan(t0, t1, color=WINDOW, alpha=WINDOW_ALPHA, linewidth=0, zorder=0, label=label)


def time_line(ax, t, label=None):
    return ax.axvline(t, color=TIME_LINE, linestyle=":", linewidth=0.9, zorder=1, label=label)


def limit_line(ax, y, label=None, keep_out=False, span=None):
    """A dashed limit; span=(t0, t1) draws it over that part of the x axis only (data units)."""
    color = KEEP_OUT if keep_out else LIMIT
    if span is None:
        return ax.axhline(y, color=color, linestyle="--", linewidth=1.1, label=label, zorder=3)
    return ax.plot(list(span), [y, y], color=color, linestyle="--", linewidth=1.1, label=label, zorder=3)[0]


def region_handle(color, label):
    """Legend handle for a filled region."""
    from matplotlib.patches import Patch
    return Patch(facecolor=color, alpha=REGION_ALPHA * 2.2, edgecolor=color, label=label)


def line_handle(color, label, ls="-", lw=1.6, marker=None, mfc=None):
    return Line2D([], [], color=color, ls=ls, lw=lw, marker=marker, markerfacecolor=mfc or color, markersize=4.5, label=label)


def legend(ax, handles=None, loc="best", **kw):
    """Frameless legend; with handles given, exactly those."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            return None
        return ax.legend(handles, labels, loc=loc, frameon=False, **kw)
    return ax.legend(handles=handles, loc=loc, frameon=False, **kw)
