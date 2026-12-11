"""Per-scenario plot configuration: what the standard dashboard figures draw for this scenario's constraints.

"dashboard" is passed to render_standard_dashboard. Describe each constraint's geometry once here and it is
drawn on the position planes (regions), the range / speed / burn plots (limits) and the time plots (windows):

  regions: [{"kind": "keep_out", "center": [R, T, N], "radius": r_m, "label": "...", "window": [i0, i1]},
            {"kind": "keep_in",  "center": [R, T, N], "radius": r_m, "label": "...", "window": [i0, i1]},
            {"kind": "waypoint", "center": [R, T, N], "radius": eps_m, "at": k, "label": "..."},
            {"kind": "cone", "axis": "-T", "half_angle_deg": a, "extent": d_m, "window": [i0, i1], "label": "..."},
            {"kind": "halfspace", "normal": "-T", "offset": d_m, "label": "..."}]
  limits:  [{"metric": "range" | "speed" | "burn", "value": v, "kind": "min" | "max", "label": "...", "window": [i0, i1]}]
           (range in m; speed and burn in m/s, drawn in mm/s)
  windows: [{"start": i0, "end": i1, "label": "..."}]       shaded on the time plots
Windows are node indices, inclusive. A keep-out or keep-in centred on the target also appears as a range
limit. Derive numbers from params so figures follow the parameters. Colors are not configured: every figure
uses the roles in runtime_rpod/Plotting/style.py. "constraint_specific" is passed unchanged to the
scenario's plot_constraint_visuals as cfg.
"""


def get_plot_config(tvec_sec=None, params=None):
    p = params or {}
    return {
        "dashboard": {
            "regions": [
                # {"kind": "keep_out", "center": [0, 0, 0], "radius": float(p.get("keep_out_radius_m", 20.0)),
                #  "label": f"keep-out {float(p.get('keep_out_radius_m', 20.0)):g} m"},
            ],
            "limits": [
                # {"metric": "speed", "value": float(p.get("max_speed_mps", 0.05)), "kind": "max",
                #  "label": f"speed limit {float(p.get('max_speed_mps', 0.05)) * 1e3:g} mm/s",
                #  "window": [int(p.get("window_start_idx", 0)), int(p.get("window_end_idx", 74))]},
            ],
            "windows": [],
        },
        "constraint_specific": {},
    }
