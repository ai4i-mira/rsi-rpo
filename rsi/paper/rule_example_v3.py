"""Render the H07v2 worked example using repetition 1 of each verified skill."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import range_gate_case as rg


INK = "#191919"
SECONDARY = "#484848"


def nodes(commit):
    batch = rg.VER / f"ev-gpt-6-luna-{commit}-split_v2-test_improvement-r1"
    with np.load(batch / rg.PROMPT / "trajectory.npz", allow_pickle=False) as data:
        return data["rtn"]


def speed_plot(ax, rtn):
    distance = np.linalg.norm(rtn[:, :3], axis=1)
    speed = np.linalg.norm(rtn[:, 3:6], axis=1) * 6000.0  # cm/min
    limit = rg.LIMIT * 6000.0
    ax.axvspan(0, rg.RADIUS, color="#F1F1F1", lw=0)
    ax.plot([0, rg.RADIUS], [limit, limit], ls=(0, (4, 2)), color=SECONDARY, lw=0.9)
    ax.text(rg.RADIUS - 0.6, limit * 1.3, "limit", ha="right", fontsize=8, style="italic")
    ax.plot(distance, speed, "-o", color=INK, lw=1.1, ms=2.7, mfc="white", mew=0.8)
    bad = (distance <= rg.RADIUS) & (speed > limit * 1.001)
    ax.plot(distance[bad], speed[bad], "x", color=INK, ms=6, mew=1.3)
    ax.set(yscale="log", xlim=(0, 60), ylim=(1, 1000),
           xlabel="Distance from the target (m)", ylabel="Relative speed (cm/min)")
    ax.text(rg.RADIUS / 2, 1050, "inside 18 m", ha="center", va="bottom", fontsize=7.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(which="both", labelsize=8, pad=2, width=0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D6D6D6", lw=0.4)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "text.color": INK, "axes.labelcolor": INK,
                         "axes.labelsize": 8, "axes.linewidth": 0.65, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.7, 4.55), facecolor="white")
    before, after = nodes("4748f1b"), nodes("bd0c301")
    inside = np.linalg.norm(before[:, :3], axis=1) <= rg.RADIUS
    worst = np.linalg.norm(before[inside, 3:6], axis=1).max() / rg.LIMIT

    left, code, chart, right = 0.019, 0.302, 0.624, 0.979
    for x, title in [(left, "Instruction"), (code, "Agent’s constraint"), (chart, "Trajectory at evaluation")]:
        fig.text(x, 0.977, title, fontsize=12.5, va="top", weight="bold")
    for y, linewidth in [(0.923, 0.85), (0.018, 0.85)]:
        fig.add_artist(Line2D([left, right], [y, y], color=INK, lw=linewidth))

    # The inter-row note is set into a single horizontal rule like a table spanner.
    fig.add_artist(Line2D([left, right], [0.482, 0.482], color="#777777", lw=0.5))
    fig.text(0.5, 0.482, "skill change from the improver", ha="center", va="center",
             fontsize=10.5, style="italic", bbox=dict(facecolor="white", edgecolor="none", pad=4))

    body = dict(fontsize=10.4, va="top", linespacing=1.28)
    mono = dict(family="monospace", fontname="Consolas", fontsize=8.4, va="top", linespacing=1.15)
    note = dict(fontsize=8.6, va="top", linespacing=1.13, color=SECONDARY)
    for y, label, verdict in [(0.894, "Docking request", f"Initial skill failed — up to {worst:.0f}× the limit"),
                              (0.438, "Improver’s rule", "Revised skill passed — within the limit")]:
        fig.text(left, y, label, fontsize=10, style="italic", va="top")
        fig.text(chart, y, verdict, fontsize=10, style="italic", va="top")

    fig.text(left, 0.828, "“We need a slow final approach.\nPlan a docking in which the\nchaser’s speed relative to the\ntarget is at most 15 cm per\nminute at any range under 18 m.”", **body)
    fig.text(left, 0.377, "“If a limit applies only inside a\nrange, don’t use min(range, limit).\nUse where(range <= radius,\nlimit, -c) instead,” and check it\nat every node inside the range.", **body)
    fig.text(code, 0.890, "# min(A, B) <= 0 encodes:\n# range >= r_limit OR\n# speed <= v_limit", color=SECONDARY, **mono)
    fig.text(code, 0.760, "jnp.minimum(\n  (r_limit - range) / r_limit,\n  (speed - v_limit) / v_limit)", **mono)
    fig.text(code, 0.622, "Improver’s diagnosis: too fast inside the zone,\nmin() picks the range term, so the speed\nis not pushed down.", **note)
    fig.text(code, 0.435, "jnp.where(\n  range <= radius,\n  speed - (limit - margin),\n  -1.0)", **mono)
    fig.text(code, 0.258, "Now only the speed limit counts inside 18 m.", **note)

    speed_plot(fig.add_axes([0.686, 0.604, 0.290, 0.203]), before)
    speed_plot(fig.add_axes([0.686, 0.151, 0.290, 0.203]), after)
    out = rg.OUT / "figures"
    fig.savefig(out / "rule_example.pending.png", dpi=320)
    fig.savefig(out / "rule_example.pending.pdf")
    for suffix in ("png", "pdf"):
        (out / f"rule_example.pending.{suffix}").replace(out / f"rule_example.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
