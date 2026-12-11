"""Constraint-specific figures for this scenario (the standard dashboard figures are automatic).

plot_constraint_visuals(ctx, figs_dir, cfg) saves one or more PNGs into figs_dir. ctx is the same object
validation receives (see validation template); cfg is get_plot_config(ctx.tvec_sec, ctx.params)
["constraint_specific"] from the plot_config module. Plot the same metric the validator checks, with its
limit and active window, so the figure shows the check.

Use the shared engine so every figure in the dashboard looks the same:
    from runtime_rpod.Plotting.figures import metric_figure      # one metric over time + limit + window
    from runtime_rpod.Plotting import style as S                 # roles and helpers for anything custom
metric_figure draws the house style (time in orbits, dashed red limit, shaded window, frameless legend).
For a custom figure: fig, ax = S.figure(); ...; S.finish(ax, title, xlabel, ylabel); S.legend(ax).
Roles: S.TRAJECTORY (the metric), S.KEEP_OUT / S.ALLOWED (forbidden / allowed regions), S.RTN (R, T, N).
The runner has already applied the style; the file name becomes the figure's caption on the dashboard.
"""
import numpy as np

from runtime_rpod.Plotting.figures import metric_figure


def plot_constraint_visuals(ctx, figs_dir, cfg):
    p = ctx.params
    period = ctx.tvec_sec[-1] / 5.0  # the horizon is five target orbits

    # Example: range to the target against a limit over its active window, drawn on the coast
    # (ctx.coast_t / ctx.coast_pos, the smooth path between nodes) so the curve is continuous.
    # limit = float(p.get("max_range_m", 30.0))
    # start, end = int(p.get("window_start_idx", 0)), int(p.get("window_end_idx", ctx.n_time - 1))
    # fig, ax = metric_figure(ctx.coast_t, np.linalg.norm(ctx.coast_pos, axis=1), title="Range to target",
    #                         ylabel="Range (m)", period_sec=period, limit=limit, limit_label=f"limit {limit:g} m",
    #                         window=(ctx.tvec_sec[start], ctx.tvec_sec[end]), window_label="active window")
    # fig.savefig(figs_dir / "range_vs_limit.png")
