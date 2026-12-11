"""Plain-text expected formulation of every constraint in prompt_constraints.json.

Used to compare agent-written constraints with our reference (constraint_library.py).
Usage: python describe_expected.py [OUT.json]  (default: rsi/results/expected_formulations.json)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import constraint_library as L  # noqa: E402

N = 75  # nodes in the campaign's horizon


def span(p, key="window", at_key="at"):
    idx = L.steps(N, p.get(key), p.get(at_key))
    if len(idx) == 1:
        return f"step {idx[0]}"
    return f"steps {idx[0]}-{idx[-1]}" if idx[-1] - idx[0] + 1 == len(idx) else f"{len(idx)} steps"


def vec(v):
    return "(" + ", ".join(f"{x:g}" for x in v) + ")"


def describe(c):
    t, p = c["type"], c["params"]
    if t == "T01":
        where = f"around {vec(p['center'])}" if any(p.get("center", [0, 0, 0])) else "around the target"
        if "radius" in p:
            math = f"||r - c|| >= {p['radius']:g} m {where}"
        else:
            a = p["semi_axes"]
            math = (f"ellipsoid {where}: ||D^-1 Q^T (r - c)|| >= 1, semi-axes {a[0]:g}/{a[1]:g}/{a[2]:g} m, "
                    f"long axis tilted {p.get('tilt_deg', 0):g} deg from +T toward +R")
        return math + f", {span(p)}", "non-convex"
    if t == "T02":
        return f"||r|| <= {p['radius']:g} m (target-centred), {span(p)}", "convex (SOC)"
    if t == "T03":
        parts = [f"||r - {vec(w['point'])}|| <= {w['eps']:g} m at {span(w)}" for w in p["points"]]
        return "; ".join(parts), "convex (SOC)"
    if t == "T04":
        if p["form"] == "halfspace":
            n = p["normal"]
            return f"half-space {n[0] if n[0] in '+-' else ''}{n.lstrip('+-')} . r >= {p['offset']:g} m, {span(p)}", "convex (linear)"
        return f"corridor |{'|, |'.join(p['axes'])}| <= {p['half_width']:g} m, {span(p)}", "convex (linear)"
    if t == "T05":
        s = f"cone about {p['axis']}, half-angle {p['half_angle_deg']:g} deg: ||(I - u u^T) r|| <= tan(theta) u.r, " \
            f"steps {L.steps(N, [p.get('start', 0), 1])[0]}-{N - 1}"
        if p.get("standoff"):
            s += f"; standoff u.r >= {p['standoff']:g} m at the window start"
        if p.get("gradual"):
            s += "; closing gradually (u.r non-increasing, above a floor to step n-3) so it reaches the target only at the end"
        return s, "convex (SOC)"
    if t == "T06":
        q = f"|v_{p['component']}|" if p.get("component") else "||v||"
        return f"{q} <= {p['v_max'] * 1e3:g} mm/s, {span(p)}", "convex (SOC)"
    if t == "T07":
        if p["kind"] == "cap":
            return f"||dv_k|| <= {p['value'] * 1e3:g} mm/s, {span(p)}", "convex (SOC)"
        return f"||dv_k|| >= {p['value'] * 1e3:g} mm/s at {span(p)}", "non-convex"
    if t == "T08":
        ws = [L.steps(N, w) for w in p["windows"]]
        wtxt = ", ".join(f"steps {w[0]}-{w[-1]}" for w in ws)
        return f"sum ||dv_k|| <= {p['budget'] * 1e3:g} mm/s over {'each of ' if len(ws) > 1 else ''}{wtxt}", "convex (SOC)"
    if t == "T09":
        if p["kind"] == "coast":
            ws = [L.steps(N, w) for w in p["windows"]]
            return "dv_k = 0 on " + ", ".join(f"steps {w[0]}-{w[-1]}" for w in ws), "convex (affine)"
        burns = p.get("burn_steps", [0, N - 2])
        return (f"burn steps chosen in advance (at most {p['max_burns']}, e.g. steps {', '.join(map(str, burns))}): "
                f"dv_k = 0 at every other step"), "convex (affine)"
    if t == "T10":
        k = p["kind"]
        if k == "range_speed":
            return f"||v|| <= {p['v0'] * 1e3:g} mm/s + {p['k'] * 1e3:g} mm/s per m * ||r||, {span(p)}", "non-convex"
        if k == "glide":
            return (f"closing rate -(r.v)/||r|| <= {p['c0'] * 1e3:g} mm/s + {p['k'] * 1e3:g} mm/s per m * ||r||, "
                    f"{span(p)}"), "non-convex"
        side = p.get("reference_side", "+N")
        return (f"one side chosen: {side} . r >= {p['min_offset']:g} m, {span(p)} (the requirement |N| >= "
                f"{p['min_offset']:g} m allows either side; the two-sided form is non-convex and does not converge)"), \
            "convex (linear)"
    raise ValueError(t)


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "rsi" / "results" / "expected_formulations.json"
    prompts = json.loads((HERE / "prompt_constraints.json").read_text(encoding="utf-8"))["prompts"]
    doc = {"note": ("Expected formulations from our reference library. Every scenario also has the runtime's "
                    "scenario-wide keep-out (||r|| >= 5 m up to 80%), which agents must NOT write themselves. "
                    "RTN: r = (R, T, N) position, v velocity; steps are node indices 0-74."),
           "prompts": []}
    for p in prompts:
        doc["prompts"].append({"id": p["id"], "prompt": p["prompt"], "goal": p["goal"],
                               "end_state_roe": L.GOALS[p["goal"]],
                               "constraints": [{"type": c["type"], "type_name": L.TYPES[c["type"]][0],
                                                "expected": describe(c)[0], "convexity": describe(c)[1]}
                                               for c in p["constraints"]]})
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
