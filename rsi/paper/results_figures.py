"""Draw the results figures of the paper from the synchronized scores (paper/results/results.json).
Writes paper/figures/heldout.pdf (held-out tests) and paper/figures/validation_epochs.pdf.
The initial skill is the same baseline as in results_metrics.py.
Each executor uses its provider colour. Both figures are sized for adjacent half-width panels."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch

from svgpath import logo as logo_path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figures"
EXECUTORS = ["haiku", "luna", "qwen"]
IMPROVER = {"haiku": "sonnet", "luna": "sol", "qwen": "sonnet"}
VERSIONS = {
    "haiku": {"Gated": "gated", "Direct": "direct", "Memory": "memory"},
    "luna": {"Gated": "gated", "Direct": "direct", "Memory": "memory"},
    "qwen": {"Gated": "gated", "Direct": "direct", "Memory": "memory"},
}
EXTRA = {"luna": ["direct_reworded"]}
# model: (full name, logo, colour of its provider)
FIG_NAME = {"haiku": "Haiku", "sonnet": "Sonnet", "luna": "Luna", "sol": "Sol", "qwen": "Qwen"}
MODEL = {
    "haiku": ("Claude Haiku 5.5", "anthropic", "#D97757"),
    "sonnet": ("Claude Sonnet 5.5", "anthropic", "#D97757"),
    "luna": ("gpt-6-luna", "openai", "#1A1A1A"),
    "sol": ("gpt-6.1-sol", "openai", "#1A1A1A"),
    "qwen": ("Qwen3.8-27B", "qwen", "#615CED"),
}
STYLE = {"Gated": ":", "Direct": "-", "Memory": "--"}
MARKER = {"Gated": "s", "Direct": "o", "Memory": "^"}
BEFORE_FILL, BEFORE_EDGE = "#F1F1F1", "#B5B5B5"
INK = "#3A3A3A"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 7.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": "0.55", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": "0.4",
})


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


rows = {(r["executor"], r["condition"], r["set"], r["version"]): r
        for r in load(ROOT / "paper/results/results.json")["rows"]}


def initial(executor, split):
    """Same rule as results_metrics.py."""
    conditions = list(VERSIONS[executor].values()) + EXTRA.get(executor, [])
    lists = sorted({tuple(rows[executor, c, split, "start"]["runs"]) for c in conditions}, key=len, reverse=True)
    distinct = []
    for runs in lists:
        if not any(kept[:len(runs)] == runs for kept in distinct):
            distinct.append(runs)
    first = tuple(rows[executor, "gated", split, "start"]["runs"])
    return list(next(runs for runs in distinct if runs[:len(first)] == first))


def mean(xs):
    return sum(xs) / len(xs)


def draw_logo(fig, model, x, y, size):
    """Logo of a model, in its shade, centred at figure coordinates (x, y); size in inches."""
    w, h = size / fig.get_figwidth(), size / fig.get_figheight()
    ax = fig.add_axes([x - w / 2, y - h / 2, w, h])
    ax.add_patch(PathPatch(logo_path(MODEL[model][1]), fc=MODEL[model][2], lw=0))
    ax.set_xlim(0, 24); ax.set_ylim(0, 24); ax.set_aspect("equal"); ax.axis("off")


def header(fig, executor, x, y, size=0.11, fs=7.5, name=None):
    logo_w = (size + 0.04) / fig.get_figwidth()
    draw_logo(fig, executor, x + logo_w / 2, y, size)
    fig.text(x + logo_w, y, name or MODEL[executor][0], va="center", ha="left", fontsize=fs, fontweight="bold",
             color=MODEL[executor][2], zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))


# ---- Shared layout ------------------------------------------------------------------------------------------------
# Both figures sit side by side at 0.49\textwidth (about 3.2 in), so they share size, margins and font sizes:
# panel titles on the same line, the plotting area at the same height, the axis label on the same baseline.
SIZE = (3.25, 3.05)
TOP, BOTTOM = 0.895, 0.17
TITLE_PAD = 6
XLABEL_Y = 0.035
FS_TICK, FS_LABEL = 8, 8.5
plt.rcParams.update({"font.size": FS_TICK, "axes.titlesize": 9, "xtick.labelsize": FS_TICK,
                     "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK})

# ---- Held-out tests: horizontal bars, one block of four rows per executor ---------------------------------------
LABELS = ["Initial", "Gated", "Direct", "Memory"]


def rates(executor, condition, split, version):
    row = rows[executor, condition, split, version]
    runs = initial(executor, split) if version == "start" else row["runs"]
    return [100 * solved / row["of"] for solved in runs]


fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
fig.subplots_adjust(left=0.185, right=0.985, top=TOP, bottom=BOTTOM, wspace=0.10)
ypos = {executor: [5.6 * block + k for k in range(4)] for block, executor in enumerate(EXECUTORS)}
for ax, split, title in zip(axes, ("test_improvement", "test_retention"), ("Improvement set", "Retention set")):
    for executor in EXECUTORS:
        shade = MODEL[executor][2]
        series = [rates(executor, "gated", split, "start")] + [
            rates(executor, condition, split, "s0-validation-best")
            for condition in VERSIONS[executor].values()]
        best = max(map(mean, series[1:]))
        for k, (runs, y) in enumerate(zip(series, ypos[executor])):
            m = mean(runs)
            ax.barh(y, m, 0.68, color=shade if k else BEFORE_FILL,
                    edgecolor=shade if k else BEFORE_EDGE, lw=0.7, zorder=2)
            # Range over the three repetitions: a dark line with caps on a white halo, visible on every bar colour.
            lo, hi = min(runs), max(runs)
            for color, width in (("white", 2.0), ("0.15", 0.9)):
                ax.plot([lo, hi], [y, y], color=color, lw=width, solid_capstyle="butt", zorder=3)
                ax.plot([lo, lo], [y - .15, y + .15], color=color, lw=width * .8, zorder=3)
                ax.plot([hi, hi], [y - .15, y + .15], color=color, lw=width * .8, zorder=3)
            # Bold marks the best variant of each executor on the improvement set only; on the retention set
            # the differences between variants are within the repetition ranges.
            ax.text(147, y, f"{m:.1f}", va="center", ha="right", fontsize=FS_TICK,
                    fontweight="bold" if split == "test_improvement" and k and m == best else "normal")
    ax.set_title(title, pad=TITLE_PAD)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 50, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.grid(axis="x", color="0.88", lw=0.55)
    ax.set_axisbelow(True)
axes[0].set_yticks([y for e in EXECUTORS for y in ypos[e]], LABELS * len(EXECUTORS))
axes[0].tick_params(axis="y", pad=2, length=0)
axes[0].set_ylim(ypos["qwen"][-1] + 0.6, -1.75)
for executor in EXECUTORS:
    pixel = axes[0].transData.transform((0, ypos[executor][0] - 1.2))
    header(fig, executor, 0.008, fig.transFigure.inverted().transform(pixel)[1], size=0.12, fs=FS_LABEL,
           name=FIG_NAME[executor])
fig.text(0.585, XLABEL_Y, "Test success rate (%)", ha="center", fontsize=FS_LABEL)
fig.savefig(FIG / "heldout.pdf")
plt.close(fig)

# ---- Validation across epochs: one panel per variant, executors labelled at the end of their lines ----------------
fig, axes = plt.subplots(1, 3, figsize=SIZE, sharey=True)
fig.subplots_adjust(left=0.135, right=0.98, top=TOP, bottom=BOTTOM, wspace=0.2)
ends = {}
for ax, name in zip(axes, LABELS[1:]):
    for executor in EXECUTORS:
        color = MODEL[executor][2]
        condition = VERSIONS[executor][name]
        baseline = mean(rates(executor, "gated", "validation", "start"))
        values = [baseline] + [mean(rates(executor, condition, "validation", f"s0-epoch{epoch}"))
                               for epoch in (1, 2, 3)]
        ax.axhline(baseline, color=color, linestyle=(0, (2, 2.5)), lw=0.9, alpha=0.75, zorder=1)
        ax.plot(range(4), values, color=color, lw=1.8, solid_capstyle="round", zorder=3,
                marker="o", ms=3.4, markevery=[1, 2, 3], clip_on=False)
        selected, = [epoch for epoch in (1, 2, 3)
                     if rows[executor, condition, "validation", f"s0-epoch{epoch}"]["selected"]]
        ax.plot(selected, values[selected], marker="o", ms=7.5, mfc="none", mec=color, mew=1.3, zorder=4,
                clip_on=False)
        ends[executor] = values[-1]
    ax.set_title(name, pad=TITLE_PAD)
    ax.set_xlim(-.2, 3.32)
    ax.set_ylim(40, 101)
    ax.set_yticks(range(40, 101, 10))
    ax.set_xticks(range(4), ["Init.", "1", "2", "3"])
    ax.tick_params(length=0, pad=2.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", lw=0.5)
axes[0].set_ylabel("Validation success rate (%)", fontsize=FS_LABEL, labelpad=3)
# Direct labels replace a legend: names to the right of the last panel, at the height of each line's end,
# pushed apart when two ends are close.
placed = []
for executor in sorted(EXECUTORS, key=lambda e: -ends[e]):
    y = ends[executor]
    for other in placed:
        y = min(y, other - 6)
    placed.append(y)
    pass  # no labels: the colours identify the executors as in Fig. 6, which sits beside this figure
fig.text(0.50, XLABEL_Y, "Training epoch", ha="center", fontsize=FS_LABEL)
fig.savefig(FIG / "validation_epochs.pdf")
plt.close(fig)

# ---- Larger models and improver capability ------------------------------------------------------------------------
# One panel per model family, on the improvement set: the smaller executor before and after RSI (direct variant)
# and the larger model of the family with the initial instructions; for Qwen, RSI with Sonnet and with Qwen itself as
# the improver. Grey outlined bars: initial instructions of the executor; solid bars: after RSI; hatched bars: the
# larger model or, for Qwen, RSI with Qwen as its own improver. Lines: minimum and maximum over three repetitions.
# The best mean of each panel is in bold.
def runs_rate(executor, condition, split, version):
    row = rows[executor, condition, split, version]
    return [100 * solved / row["of"] for solved in row["runs"]]


# Colour identifies the model family only. Fill identifies the case: grey for the initial instructions, solid for the
# instructions after RSI, hatched for RSI with the executor as its own improver (Qwen only). Row labels give the model
# name without the family prefix, which the logo above the panel provides.
# Same layout, sizes and naming as Fig. 6: one block per executor (logo and short name), rows named by condition.
PANELS = [
    ("haiku", [("Haiku, initial", "initial", rates("haiku", "gated", "test_improvement", "start")),
               ("Haiku, RSI", "rsi", runs_rate("haiku", "direct", "test_improvement", "s0-validation-best")),
               ("Sonnet, initial", "initial", runs_rate("sonnet", "initial_skill", "test_improvement", "initial_skill"))]),
    ("luna", [("Luna, initial", "initial", rates("luna", "gated", "test_improvement", "start")),
              ("Luna, RSI", "rsi", runs_rate("luna", "direct", "test_improvement", "s0-validation-best")),
              ("Sol, initial", "initial", runs_rate("sol", "initial_skill", "test_improvement", "initial_skill"))]),
    ("qwen", [("Qwen, initial", "initial", rates("qwen", "gated", "test_improvement", "start")),
              ("Qwen, RSI (Sonnet)", "rsi", runs_rate("qwen", "direct", "test_improvement", "s0-validation-best")),
              ("Qwen, RSI (Qwen)", "rsi", runs_rate("qwen", "direct_qwen_improver", "test_improvement", "s0-validation-best"))]),
]
FIG8_HEIGHT = 2.6
fig, ax = plt.subplots(figsize=(SIZE[0], FIG8_HEIGHT))
# Margins in inches equal to Fig. 6; a wider label column for the descriptive row labels.
fig.subplots_adjust(left=0.33, right=0.985, top=1 - (1 - TOP) * SIZE[1] / FIG8_HEIGHT,
                    bottom=BOTTOM * SIZE[1] / FIG8_HEIGHT)


def styled_bar(ax, k, m, style, color, height=0.68):
    if style == "initial":  # as the grey "Initial" bars of Fig. 6
        ax.barh(k, m, height, color=BEFORE_FILL, edgecolor=BEFORE_EDGE, lw=0.7, zorder=2)
    elif style == "rsi":
        ax.barh(k, m, height, color=color, edgecolor=color, lw=0.7, zorder=2)
    else:
        ax.barh(k, m, height, facecolor="white", edgecolor=color, hatch="//////", lw=0.9, zorder=2)


ticks, labels, firsts, y = [], [], [], 0.0
for executor, bars in PANELS:
    color = MODEL[executor][2]
    best = max(mean(r) for _, _, r in bars)
    firsts.append((executor, y))
    for label, style, runs in bars:
        m = mean(runs)
        styled_bar(ax, y, m, style, color)
        lo, hi = min(runs), max(runs)
        for c, w in (("white", 2.0), ("0.15", 0.9)):  # same whiskers as Fig. 6
            ax.plot([lo, hi], [y, y], color=c, lw=w, solid_capstyle="butt", zorder=3)
            ax.plot([lo, lo], [y - .15, y + .15], color=c, lw=w * .8, zorder=3)
            ax.plot([hi, hi], [y - .15, y + .15], color=c, lw=w * .8, zorder=3)
        ax.text(147, y, f"{m:.1f}", va="center", ha="right", fontsize=FS_TICK,
                fontweight="bold" if m == best else "normal")
        ticks.append(y); labels.append(label); y += 1
    y += 1.6
ax.set_yticks(ticks, labels)
ax.set_ylim(ticks[-1] + 0.6, -1.75)
ax.set_xlim(0, 148)
ax.set_xticks([0, 50, 100])
ax.spines["bottom"].set_bounds(0, 100)
ax.tick_params(axis="y", pad=2, length=0)
ax.tick_params(axis="x", length=2.5, pad=2)
ax.grid(axis="x", color="0.88", lw=0.55)
ax.set_axisbelow(True)
for executor, first in firsts:  # the block is a model family: its logo only, the rows name the models
    pixel = ax.transData.transform((0, first - 1.2))
    draw_logo(fig, executor, 0.03, fig.transFigure.inverted().transform(pixel)[1], 0.12)
from matplotlib.patches import Patch
NEUTRAL = "0.35"
handles = [Patch(facecolor=BEFORE_FILL, edgecolor=BEFORE_EDGE, label="Initial instructions"),
           Patch(facecolor=NEUTRAL, edgecolor=NEUTRAL, label="After RSI"),
           Patch(facecolor="white", edgecolor=NEUTRAL, hatch="//////", label="Self-improver")]
fig.text(0.62, XLABEL_Y * SIZE[1] / FIG8_HEIGHT, "Improvement-set success rate (%)", ha="center",
         fontsize=FS_LABEL)
fig.savefig(FIG / "larger_model.pdf")
plt.close(fig)
# ---- Robustness to rewording: Fig. 6 layout, three rows per executor --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(SIZE[0], FIG8_HEIGHT), sharey=True)
fig.subplots_adjust(left=0.185, right=0.985, top=1 - (1 - TOP) * SIZE[1] / FIG8_HEIGHT,
                    bottom=BOTTOM * SIZE[1] / FIG8_HEIGHT, wspace=0.10)
ROBUST = [("Initial", "initial", lambda e, s: rates(e, "gated", s, "start")),
          ("Original", "rsi", lambda e, s: rates(e, "direct", s, "s0-validation-best")),
          ("Reworded", "rsi", lambda e, s: rates(e, "direct_reworded", s, "s0-validation-best"))]
ypos = {executor: [4.6 * block + k for k in range(3)] for block, executor in enumerate(EXECUTORS)}
for ax, split, title in zip(axes, ("test_improvement", "test_retention"), ("Improvement set", "Retention set")):
    for executor in EXECUTORS:
        color = MODEL[executor][2]
        for (label, style, get), y in zip(ROBUST, ypos[executor]):
            runs = get(executor, split)
            m = mean(runs)
            styled_bar(ax, y, m, style, color)
            lo, hi = min(runs), max(runs)
            for c, w in (("white", 2.0), ("0.15", 0.9)):
                ax.plot([lo, hi], [y, y], color=c, lw=w, solid_capstyle="butt", zorder=3)
                ax.plot([lo, lo], [y - .15, y + .15], color=c, lw=w * .8, zorder=3)
                ax.plot([hi, hi], [y - .15, y + .15], color=c, lw=w * .8, zorder=3)
            ax.text(147, y, f"{m:.1f}", va="center", ha="right", fontsize=FS_TICK)
    ax.set_title(title, pad=TITLE_PAD)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 50, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.grid(axis="x", color="0.88", lw=0.55)
    ax.set_axisbelow(True)
axes[0].set_yticks([y for e in EXECUTORS for y in ypos[e]], [r[0] for r in ROBUST] * len(EXECUTORS))
axes[0].tick_params(axis="y", pad=2, length=0)
axes[0].set_ylim(ypos["qwen"][-1] + 0.6, -1.75)
for executor in EXECUTORS:
    pixel = axes[0].transData.transform((0, ypos[executor][0] - 1.2))
    header(fig, executor, 0.008, fig.transFigure.inverted().transform(pixel)[1], size=0.12, fs=FS_LABEL,
           name=FIG_NAME[executor])
fig.text(0.585, XLABEL_Y * SIZE[1] / FIG8_HEIGHT, "Test success rate (%)", ha="center", fontsize=FS_LABEL)
fig.savefig(FIG / "robustness.pdf")
plt.close(fig)
# ---- Larger models: tokens as improver over the whole of training versus as executor on one request ------------
# One unit for both families, tokens without cache reads (non-cached input plus output): the Codex improver (Sol)
# reports only this unit, and the Claude improver (Sonnet) is reduced to it by subtracting its cache reads
# (results_metrics.py, token_breakdown.json). Qwen is left out: its improver is Sonnet, not a larger Qwen model, and its
# harness does not report cached tokens. Two variants are drawn for comparison: B annotates the improver's share of the
# training tokens next to its bar, A adds the executor's training tokens on a logarithmic axis.
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

breakdown = load(ROOT / "paper/data/token_breakdown.json")
TOK = load(ROOT / "paper/results/results.json")["tokens"]
per_request = {m: TOK[f"{m}/initial_skill"]["test"]["initial_skill"]["test_improvement"]["per_run"]["total_without_cached"]
               for m in ("sonnet", "sol")}
TOKEN_BLOCKS = [("haiku", "sonnet", breakdown["haiku-direct"]), ("luna", "sol", breakdown["luna-direct"])]
BLOCK_GAP = 4.2
# Fig. 8 spans 13.55 row units, the token figure (2 + 4.2 + 2 + 1.3 + 1.7) = 11.2 on the same axis height.
TOKEN_BAR = 0.68 * 11.2 / 13.55


def token_figure(name, rows_of, log, header_name):
    fig, ax = plt.subplots(figsize=(SIZE[0], FIG8_HEIGHT))
    fig.subplots_adjust(left=0.36 if log else 0.33, right=0.86 if log else 0.985,
                        top=1 - (1 - TOP) * SIZE[1] / FIG8_HEIGHT, bottom=BOTTOM * SIZE[1] / FIG8_HEIGHT)
    ticks, labels, tops = [], [], []
    for block, (executor, larger, b) in enumerate(TOKEN_BLOCKS):
        y0 = BLOCK_GAP * block
        tops.append((larger, y0))
        for k, (label, value, style, note) in enumerate(rows_of(executor, larger, b)):
            styled_bar(ax, y0 + k, value, style, MODEL[larger][2], height=TOKEN_BAR)
            text = f"{value / 1e6:.1f}M" if value >= 1e6 else f"{value / 1e3:.0f}k"
            if log:
                ax.text(value * 1.25, y0 + k, text, va="center", ha="left", fontsize=FS_TICK, clip_on=False)
            else:  # right-aligned column, as the values of the figure beside it
                ax.text(30.8e6, y0 + k, text, va="center", ha="right", fontsize=FS_TICK)
            ticks.append(y0 + k); labels.append(label)
    ax.set_yticks(ticks, labels)
    last = ticks[-1]
    ax.set_ylim(last + 1.3, -1.7)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(1e4, 1e8)
        ax.xaxis.set_major_locator(FixedLocator([1e4, 1e5, 1e6, 1e7, 1e8]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e4: "10k", 1e5: "100k", 1e6: "1M", 1e7: "10M",
                                                                 1e8: "100M"}[v]))
        xlabel = "Tokens without cache reads (log scale)"
    else:
        ax.set_xlim(0, 31e6)
        ax.set_xticks([0, 10e6, 20e6], ["0", "10M", "20M"])
        ax.spines["bottom"].set_bounds(0, 21e6)
        xlabel = "Tokens without cache reads"
    ax.figure.texts.clear() if False else None
    ax.tick_params(axis="y", pad=2, length=0)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.grid(axis="x", color="0.88", lw=0.55)
    ax.set_axisbelow(True)
    for larger, y0 in tops:
        pixel = ax.transData.transform((ax.get_xlim()[0], y0 - 1.2))
        fy = fig.transFigure.inverted().transform(pixel)[1]
        if header_name:  # every row is about the larger model: logo and its name
            header(fig, larger, 0.008, fy, size=0.12, fs=FS_LABEL, name=FIG_NAME[larger])
        else:
            draw_logo(fig, larger, 0.03, fy, 0.12)
    fig.text(0.62, XLABEL_Y * SIZE[1] / FIG8_HEIGHT, xlabel, ha="center", fontsize=FS_LABEL)
    fig.savefig(FIG / name)
    plt.close(fig)


# Training tokens of the executor and of the improver, and the tokens of one request of the larger model, on a linear
# axis with the exact values in a right-aligned column.
token_figure("tokens.pdf", lambda e, m, b: [
    ("Executor", b["executor"], "rsi", None),
    ("Improver", b["improver"], "rsi", None),
    (f"{FIG_NAME[m]}, per request", per_request[m], "rsi", None)], log=False, header_name=False)

fig = plt.figure(figsize=(6.6, 0.2))
fig.legend(handles=handles, loc="center", ncol=3, frameon=False, handlelength=1.3, handleheight=0.75,
           handletextpad=0.35, columnspacing=1.8, fontsize=FS_TICK)
fig.savefig(FIG / "legend_rsi.pdf")
plt.close(fig)
print("wrote figures, including", FIG / "tokens.pdf")
