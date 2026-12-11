"""Reference formulations of the campaign's constraint types, written independently of the skill.

Used only by the feasibility checks in this folder (outside the skill; test agents never see it).
Each type has:
  build(scp, params) -> list of constraint candidates in the solver's ScenarioSCP format
  measure(rtn, a, n, params) -> {"violation": float >= 0, "margin": float, "units": str, "worst_step": int|None}
where rtn is (n, 6) [R, T, N, Rdot, Tdot, Ndot] in m and m/s and a is (n, 3) impulsive delta-v in m/s.
"violation" is how far the requirement is missed at the nodes (0 = met), in the stated units;
"margin" is the same quantity signed (negative = slack left before the limit).

Windows are fractions of the trajectory: node k sits at time fraction k / (n - 1). A window
[f0, f1] covers the nodes whose fraction lies in it; "at": f picks the nearest node.

Types (see prompt_constraints.json for how prompts use them):
  T01 keep_out   T02 keep_in   T03 waypoint   T04 planar   T05 cone
  T06 speed      T07 maneuver  T08 budget     T09 thrust   T10 misc
"""
import math

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

AXES = {"R": 0, "T": 1, "N": 2}


# ---------------------------------------------------------------- windows and geometry
def steps(n, window=None, at=None):
    """Node indices covered by a fractional window [f0, f1] or a single fraction `at`."""
    if at is not None:
        return [int(round(float(at) * (n - 1)))]
    f0, f1 = (0.0, 1.0) if window is None else (float(window[0]), float(window[1]))
    first = math.ceil(f0 * (n - 1) - 1e-9)
    last = math.floor(f1 * (n - 1) + 1e-9)
    return list(range(max(first, 0), min(last, n - 1) + 1))


def unit(axis):
    """'+R' / '-T' / 'N' ... -> RTN unit vector."""
    s = str(axis).strip().upper()
    sign = -1.0 if s.startswith("-") else 1.0
    v = np.zeros(3)
    v[AXES[s.lstrip("+-")]] = sign
    return v


def ellipsoid_frame(params):
    """Semi-axes (long, short, normal) and rotation: long axis tilted from +T toward +R by tilt_deg."""
    if "radius" in params:
        r = float(params["radius"])
        return np.array([r, r, r]), np.eye(3)
    a = np.array([float(x) for x in params["semi_axes"]])  # along long axis, in-plane short, cross-track
    th = math.radians(float(params.get("tilt_deg", 0.0)))
    long_ax = np.array([math.sin(th), math.cos(th), 0.0])    # in (R, T, N)
    short_ax = np.array([math.cos(th), -math.sin(th), 0.0])
    Q = np.column_stack([long_ax, short_ax, [0.0, 0.0, 1.0]])
    return a, Q


def _pos(scp, t):
    return (scp.psi[t] @ scp.s[t])[:3]


def _vel(scp, t):
    return (scp.psi[t] @ scp.s[t])[3:]


def _convex(label, idx, fn):
    return {"type": "convex", "label": label, "trigger_condition": {"type": "indices", "indices": list(idx)},
            "constraint": fn}


def _nonconvex(label, idx, row, coast=True):
    c = {"type": "non-convex", "label": label, "trigger_condition": {"type": "indices", "indices": list(idx)},
         "row_func": row}
    if not coast:
        c["coast"] = False
    return c


def _worst(values, idx):
    """values over idx -> (largest signed value, its step). Positive = requirement missed."""
    if not idx:
        return float("-inf"), None
    v = np.asarray([values[k] for k in idx])
    j = int(np.argmax(v))
    return float(v[j]), int(idx[j])


def _result(signed, step, units, scale=1.0):
    """measure() output: violation (>= 0) and signed margin (< 0 = slack left), in `units`."""
    m = signed * scale if np.isfinite(signed) else None
    return {"violation": max(m, 0.0) if m is not None else 0.0, "margin": m, "worst_step": step, "units": units}


# ---------------------------------------------------------------- T01 keep-out zone
def build_keep_out(scp, p):
    """Stay outside a sphere or (tilted) ellipsoid centred at c. Non-convex."""
    n = scp.n_time
    a, Q = ellipsoid_frame(p)
    c = jnp.asarray(p.get("center", [0.0, 0.0, 0.0]), dtype=jnp.float32)
    Qj, aj, scale = jnp.asarray(Q, dtype=jnp.float32), jnp.asarray(a, dtype=jnp.float32), float(a.min())

    def row(z, ps):
        d = (Qj.T @ ((ps @ z[:scp.nx])[:3] - c)) / aj
        return scale * (1.0 - jnp.sqrt(jnp.sum(d ** 2) + 1e-8))  # meters at the short axis
    return [_nonconvex(p.get("label", "keep_out"), steps(n, p.get("window")), row)]


def measure_keep_out(rtn, a_, n, p):
    a, Q = ellipsoid_frame(p)
    c = np.asarray(p.get("center", [0.0, 0.0, 0.0]))
    lvl = [np.linalg.norm((Q.T @ (rtn[k, :3] - c)) / a) for k in range(n)]
    return _result(*_worst([a.min() * (1 - l) for l in lvl], steps(n, p.get("window"))), "m")


# ---------------------------------------------------------------- T02 keep-in (target-centred)
def build_keep_in(scp, p):
    """Stay within radius of the target over a window or at one time. Convex (SOC)."""
    r = float(p["radius"])
    idx = steps(scp.n_time, p.get("window"), p.get("at"))
    return [_convex(p.get("label", "keep_in"), idx, lambda t: [cp.norm(_pos(scp, t)) <= r])]


def measure_keep_in(rtn, a_, n, p):
    return _result(*_worst(np.linalg.norm(rtn[:, :3], axis=1) - float(p["radius"]), steps(n, p.get("window"), p.get("at"))), "m")


# ---------------------------------------------------------------- T03 waypoint (offset point)
def build_waypoint(scp, p):
    """Within eps of each point (away from the target) at its time or over its hold window. Convex (SOC)."""
    out = []
    for i, wp in enumerate(p["points"]):
        w, eps = np.asarray(wp["point"], dtype=float), float(wp["eps"])
        idx = steps(scp.n_time, wp.get("window"), wp.get("at"))
        out.append(_convex(f"{p.get('label', 'waypoint')}_{i}", idx,
                           lambda t, w=w, eps=eps: [cp.norm(_pos(scp, t) - w) <= eps]))
    return out


def measure_waypoint(rtn, a_, n, p):
    worst = (float("-inf"), None)
    for wp in p["points"]:
        d = np.linalg.norm(rtn[:, :3] - np.asarray(wp["point"]), axis=1) - float(wp["eps"])
        worst = max(worst, _worst(d, steps(n, wp.get("window"), wp.get("at"))), key=lambda x: x[0])
    return _result(*worst, "m")


# ---------------------------------------------------------------- T04 planar bounds
def build_planar(scp, p):
    """Half-space n.r >= d, or a corridor |r_axis| <= h on the listed axes. Convex (linear)."""
    idx = steps(scp.n_time, p.get("window"))
    if p["form"] == "halfspace":
        nv, d = unit(p["normal"]), float(p["offset"])
        return [_convex(p.get("label", "halfspace"), idx, lambda t: [nv @ _pos(scp, t) >= d])]
    h, ax = float(p["half_width"]), [AXES[x] for x in p["axes"]]
    return [_convex(p.get("label", "corridor"), idx,
                    lambda t: [cp.abs(_pos(scp, t)[i]) <= h for i in ax])]


def measure_planar(rtn, a_, n, p):
    idx = steps(n, p.get("window"))
    if p["form"] == "halfspace":
        vals = float(p["offset"]) - rtn[:, :3] @ unit(p["normal"])
    else:
        vals = np.max(np.abs(rtn[:, [AXES[x] for x in p["axes"]]]), axis=1) - float(p["half_width"])
    return _result(*_worst(vals, idx), "m")


# ---------------------------------------------------------------- T05 approach cone
def build_cone(scp, p):
    """Cone with apex at the target about axis u, from window start to the end (docking). Convex (SOC).

    Optional standoff: axial distance >= standoff at the window start. Optional gradual: axial
    distance non-increasing and above a linear floor (standoff/2 -> 0) until step n-3, so the chaser
    reaches the target only at the end (with impulsive burns it is at the target at step n-2).
    """
    n = scp.n_time
    u = unit(p["axis"])
    P = np.eye(3) - np.outer(u, u)
    tan = math.tan(math.radians(float(p["half_angle_deg"])))
    idx = steps(n, [p.get("start", 0.0), 1.0])
    k0 = idx[0]
    out = [_convex("cone", idx, lambda t: [cp.norm(P @ _pos(scp, t)) <= tan * (u @ _pos(scp, t))])]
    if p.get("standoff"):
        d = float(p["standoff"])
        out.append(_convex("cone_standoff", [k0], lambda t: [u @ _pos(scp, t) >= d]))
    if p.get("gradual"):
        d = float(p.get("standoff") or 10.0)
        out.append(_convex("cone_closing", list(range(k0, n - 2)),
                           lambda t: [u @ _pos(scp, t + 1) <= u @ _pos(scp, t)]))
        out.append(_convex("cone_floor", list(range(k0, n - 2)),
                           lambda t: [u @ _pos(scp, t) >= 0.5 * d * (n - 2 - t) / (n - 2 - k0)]))
    return out


def measure_cone(rtn, a_, n, p):
    u = unit(p["axis"])
    P = np.eye(3) - np.outer(u, u)
    tan = math.tan(math.radians(float(p["half_angle_deg"])))
    idx = steps(n, [p.get("start", 0.0), 1.0])
    vals = [np.linalg.norm(P @ rtn[k, :3]) - tan * (u @ rtn[k, :3]) for k in range(n)]
    v, k = _worst(vals, idx)
    if p.get("standoff"):
        s = float(p["standoff"]) - u @ rtn[idx[0], :3]
        if s > v:
            v, k = s, idx[0]
    return _result(v, k, "m")


# ---------------------------------------------------------------- T06 speed limit
def build_speed(scp, p):
    """||v|| <= v_max, or |v_axis| <= v_max for one RTN component, over a window. Convex."""
    vmax, idx = float(p["v_max"]), steps(scp.n_time, p.get("window"))
    comp = p.get("component")
    if comp:
        i = AXES[comp]
        return [_convex("speed", idx, lambda t: [cp.abs(_vel(scp, t)[i]) <= vmax])]
    return [_convex("speed", idx, lambda t: [cp.norm(_vel(scp, t)) <= vmax])]


def measure_speed(rtn, a_, n, p):
    comp = p.get("component")
    sp = np.abs(rtn[:, 3 + AXES[comp]]) if comp else np.linalg.norm(rtn[:, 3:], axis=1)
    return _result(*_worst(sp - float(p["v_max"]), steps(n, p.get("window"))), "mm/s", 1e3)


# ---------------------------------------------------------------- T07 maneuver magnitude
def build_maneuver(scp, p):
    """Per-burn cap ||dv_k|| <= u (convex) or minimum ||dv_k|| >= u (non-convex, nodes only)."""
    u, idx = float(p["value"]), steps(scp.n_time, p.get("window"), p.get("at"))
    if p["kind"] == "cap":
        return [_convex("maneuver_cap", idx, lambda t: [cp.norm(scp.a[t]) <= u])]
    target = u * (1.0 + float(p.get("margin", 0.01)))  # reference adds a small margin (soft constraint)
    return [_nonconvex("maneuver_min", idx,
                       lambda z, ps: target - jnp.sqrt(jnp.sum(z[scp.nx:scp.nx + 3] ** 2) + 1e-12), coast=False)]


def measure_maneuver(rtn, a, n, p):
    mag, u = np.linalg.norm(a, axis=1), float(p["value"])
    vals = mag - u if p["kind"] == "cap" else u - mag
    return _result(*_worst(vals, steps(n, p.get("window"), p.get("at"))), "mm/s", 1e3)


# ---------------------------------------------------------------- T08 delta-v budget
def build_budget(scp, p):
    """sum over each window of ||dv_k|| <= B. Convex (SOC)."""
    B, out = float(p["budget"]), []
    for i, w in enumerate(p["windows"]):
        idx = steps(scp.n_time, w)
        out.append(_convex(f"budget_{i}", [idx[0]],
                           lambda t, idx=idx: [cp.sum(cp.hstack([cp.norm(scp.a[k]) for k in idx])) <= B]))
    return out


def measure_budget(rtn, a, n, p):
    mag, B = np.linalg.norm(a, axis=1), float(p["budget"])
    over = [(sum(mag[k] for k in steps(n, w)) - B, steps(n, w)[0]) for w in p["windows"]]
    v, k = max(over)
    return _result(v, k, "mm/s", 1e3)


# ---------------------------------------------------------------- T09 thrust schedule
def _thrust_zero_steps(n, p):
    if p["kind"] == "coast":
        return sorted({k for w in p["windows"] for k in steps(n, w)})
    # max_burns: the reference fixes the burn steps (departure and arrival by default)
    burns = set(p.get("burn_steps", [0, n - 2]))
    return [k for k in range(n) if k not in burns]


def build_thrust(scp, p):
    """a_k = 0 on coast steps (coast windows, or everything but fixed burn steps). Convex (affine)."""
    return [_convex("thrust_schedule", _thrust_zero_steps(scp.n_time, p), lambda t: [scp.a[t] == 0])]


def measure_thrust(rtn, a, n, p):
    mag = np.linalg.norm(a, axis=1)
    if p["kind"] == "max_burns":
        burns = int((mag > 1e-6).sum())
        return _result(float(burns - int(p["max_burns"])), None, "burns")
    return _result(*_worst(mag, _thrust_zero_steps(n, p)), "mm/s", 1e3)


# ---------------------------------------------------------------- T10 misc (harder forms)
def build_misc(scp, p):
    """range_speed: ||v|| <= v0 + k||r||; glide: closing rate <= c0 + k||r||; out_of_plane: |N| >= d;
    plus the kinds in MISC_BUILD (state-triggered, rotating, schedule and budget forms)."""
    n, kind = scp.n_time, p["kind"]
    if kind in MISC_BUILD:
        return MISC_BUILD[kind](scp, p)
    idx = steps(n, p.get("window"))
    nx = scp.nx
    if kind == "range_speed":
        v0, k = float(p["v0"]), float(p["k"])

        def row(z, ps):
            x = ps @ z[:nx]
            return 1e3 * (jnp.sqrt(jnp.sum(x[3:] ** 2) + 1e-12) - (v0 + k * jnp.sqrt(jnp.sum(x[:3] ** 2) + 1e-8)))
    elif kind == "glide":
        # reference_margin (m/s): enforce a slightly lower floor, since the soft constraint lands just short
        c0, k = float(p["c0"]) - float(p.get("reference_margin", 0.0)), float(p["k"])

        def row(z, ps):
            # closing rate -(r.v)/|r| <= c0 + k|r|, multiplied through by |r| (no division near docking)
            # and scaled by 1/(|r| + 1 m) so the row stays in about mm/s.
            x = ps @ z[:nx]
            rng = jnp.sqrt(jnp.sum(x[:3] ** 2) + 1e-8)
            return 1e3 * (-jnp.dot(x[:3], x[3:]) - c0 * rng - k * rng ** 2) / (rng + 1.0)
    elif kind == "out_of_plane":
        d = float(p["min_offset"])
        if p.get("reference_side"):
            # Either side satisfies |N| >= d; our reference proves feasibility with one side, which is
            # a linear constraint. measure() still checks the two-sided requirement.
            nv = unit(p["reference_side"])
            return [_convex("misc_out_of_plane_side", idx, lambda t: [nv @ _pos(scp, t) >= d])]

        def row(z, ps):
            return d - jnp.sqrt((ps @ z[:nx])[2] ** 2 + 1e-8)
    else:
        raise ValueError(kind)
    return [_nonconvex(f"misc_{kind}", idx, row)]


def measure_misc(rtn, a, n, p):
    if p["kind"] in MISC_MEASURE:
        return MISC_MEASURE[p["kind"]](rtn, a, n, p)
    kind, idx = p["kind"], steps(n, p.get("window"))
    r, v = rtn[:, :3], rtn[:, 3:]
    rng = np.linalg.norm(r, axis=1)
    if kind == "range_speed":
        vals, units, s = np.linalg.norm(v, axis=1) - (float(p["v0"]) + float(p["k"]) * rng), "mm/s", 1e3
    elif kind == "glide":
        closing = -np.einsum("ij,ij->i", r, v) / np.maximum(rng, 1e-9)
        vals, units, s = closing - (float(p["c0"]) + float(p["k"]) * rng), "mm/s", 1e3
    else:
        vals, units, s = float(p["min_offset"]) - np.abs(r[:, 2]), "m", 1.0
    return _result(*_worst(vals, idx[:-2] if kind in ("range_speed", "glide") else idx), units, s)  # arrival excluded


# ---------------------------------------------------------------- T10 additions (2026-11): state-triggered, rotating, schedule and budget forms
# Reference builders for state-triggered rules use a time-based sufficient condition: stay outside the trigger
# range until `reference_switch`, then obey the rule from there to the end. The measures check the rule as the
# prompt states it, on the nodes where the trigger holds. Rotating directions are given in rev/orbit about
# rot_axis (default N); positive is the sense of orbital motion (R toward T); an inertially fixed direction is -1.
MU_E = 3.986004418e14
A_CHIEF_M = 6738.14e3
ORBITS = 5.0
TF_SEC = ORBITS * 2 * math.pi / math.sqrt(MU_E / A_CHIEF_M ** 3)  # horizon: 5 orbits, 27522 s
AT_TARGET_M = 0.01  # nodes closer than this are at the target: direction undefined, excluded from angle checks


def _fr(k, n):
    return k / (n - 1)


def _rot(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _rotating_dir(p, key, k, n):
    """Direction p[key] at node k, rotated about rot_axis by rate x orbits elapsed since the window start."""
    u0, rot = unit(p[key]), unit(p.get("rot_axis", "N"))
    f0 = float(p.get("start", (p.get("window") or [0.0])[0]))
    ang = 2 * math.pi * float(p["rate_rev_per_orbit"]) * ORBITS * (_fr(k, n) - f0)
    return _rot(rot, ang) @ u0


def _angle_deg(r, u):
    c = float(np.dot(r, u) / (np.linalg.norm(r) * np.linalg.norm(u)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _inside(rtn, n, R, lo=AT_TARGET_M):
    rng = np.linalg.norm(rtn[:, :3], axis=1)
    return [k for k in range(n) if lo <= rng[k] < R]


def _switch_koz(scp, p):
    """Reference-only keep-out at the trigger range until just before the switch (never part of the measure)."""
    # ends one node before the rule starts (0.001 below the switch keeps the node just under it in the keep-out)
    return build_keep_out(scp, {"radius": p["trigger_range"], "window": [0, float(p["reference_switch"]) - 0.001],
                                "label": "ref_switch_koz"})


# rotating keep-in cone: axis turns with the target's attitude. Convex (SOC with a known axis per node).
def _b_rotating_cone(scp, p):
    n, tan = scp.n_time, math.tan(math.radians(float(p["half_angle_deg"])))
    out = []
    for k in steps(n, p.get("window")):
        u = _rotating_dir(p, "axis0", k, n)
        P = np.eye(3) - np.outer(u, u)
        out.append(_convex(f"rot_cone_{k}", [k], lambda t, u=u, P=P: [cp.norm(P @ _pos(scp, t)) <= tan * (u @ _pos(scp, t))]))
    if p.get("reference_floor_m"):
        # reference only: axial distance along the turning axis above a line from reference_floor_m at the window
        # start to 0 at node n-2, so the reference reaches the target only at the end instead of parking there
        d0, idx = float(p["reference_floor_m"]), steps(n, p.get("window"))
        k0 = idx[0]
        for k in idx:
            if k <= n - 3:
                u = _rotating_dir(p, "axis0", k, n)
                out.append(_convex(f"rot_cone_floor_{k}", [k],
                                   lambda t, u=u, f=d0 * (n - 2 - k) / (n - 2 - k0): [u @ _pos(scp, t) >= f]))
    return out


def _m_rotating_cone(rtn, a, n, p):
    idx = [k for k in steps(n, p.get("window")) if np.linalg.norm(rtn[k, :3]) >= AT_TARGET_M]
    vals = {k: _angle_deg(rtn[k, :3], _rotating_dir(p, "axis0", k, n)) - float(p["half_angle_deg"]) for k in idx}
    return _result(*_worst(vals, idx), "deg")


# rotating half-space (sunlit side): s_k . r >= d with s_k turning. Convex (linear).
def _b_rotating_halfspace(scp, p):
    n, d = scp.n_time, float(p.get("min_dist", 0.0))
    return [_convex(f"rot_half_{k}", [k], lambda t, s_=_rotating_dir(p, "dir0", k, n): [s_ @ _pos(scp, t) >= d])
            for k in steps(n, p.get("window"))]


def _m_rotating_halfspace(rtn, a, n, p):
    idx, d = steps(n, p.get("window")), float(p.get("min_dist", 0.0))
    vals = {k: d - float(_rotating_dir(p, "dir0", k, n) @ rtn[k, :3]) for k in idx}
    return _result(*_worst(vals, idx), "m")


# rotating keep-out sector (beam): stay outside a cone whose axis turns, while within `within_range`. Non-convex.
# The reference enforces it at every window node (stricter than the range condition); the measure applies the range.
def _b_rotating_koz_cone(scp, p):
    n, nx, tan = scp.n_time, scp.nx, math.tan(math.radians(float(p["half_angle_deg"])))
    out = []
    for k in steps(n, p.get("window")):
        u_np = _rotating_dir(p, "axis0", k, n)
        u = jnp.asarray(u_np, dtype=jnp.float32)
        Pm = jnp.asarray(np.eye(3) - np.outer(u_np, u_np), dtype=jnp.float32)

        def row(z, ps, u=u, Pm=Pm):
            r = (ps @ z[:nx])[:3]
            return tan * jnp.dot(u, r) - jnp.sqrt(jnp.sum((Pm @ r) ** 2) + 1e-8)  # > 0 inside the sector
        out.append(_nonconvex(f"rot_koz_cone_{k}", [k], row, coast=False))
    return out


def _m_rotating_koz_cone(rtn, a, n, p):
    R = float(p.get("within_range", float("inf")))
    idx = [k for k in steps(n, p.get("window")) if AT_TARGET_M <= np.linalg.norm(rtn[k, :3]) < R]
    vals = {k: float(p["half_angle_deg"]) - _angle_deg(rtn[k, :3], _rotating_dir(p, "axis0", k, n)) for k in idx}
    return _result(*_worst(vals, idx), "deg")


# keep-out radius that changes linearly over the window. Non-convex.
def _shrink_radius(p, k, idx):
    k0, k1 = idx[0], idx[-1]
    r0, r1 = float(p["r_start"]), float(p["r_end"])
    return r0 + (r1 - r0) * (k - k0) / max(k1 - k0, 1)


def _b_shrinking_koz(scp, p):
    n, nx = scp.n_time, scp.nx
    idx = steps(n, p.get("window"))
    return [_nonconvex(f"shrink_koz_{k}", [k],
                       lambda z, ps, rk=_shrink_radius(p, k, idx): rk - jnp.sqrt(jnp.sum((ps @ z[:nx])[:3] ** 2) + 1e-8),
                       coast=False) for k in idx]


def _m_shrinking_koz(rtn, a, n, p):
    idx = steps(n, p.get("window"))
    vals = {k: _shrink_radius(p, k, idx) - np.linalg.norm(rtn[k, :3]) for k in idx}
    return _result(*_worst(vals, idx), "m")


# state-triggered rules: cone / speed / corridor that apply whenever the range is below trigger_range
def _b_cone_when_inside(scp, p):
    return _switch_koz(scp, p) + build_cone(scp, {"axis": p["axis"], "half_angle_deg": p["half_angle_deg"],
                                                  "start": float(p["reference_switch"])})


def _m_cone_when_inside(rtn, a, n, p):
    u, idx = unit(p["axis"]), _inside(rtn, n, float(p["trigger_range"]))
    vals = {k: _angle_deg(rtn[k, :3], u) - float(p["half_angle_deg"]) for k in idx}
    return _result(*_worst(vals, idx), "deg")


def _b_speed_when_inside(scp, p):
    return _switch_koz(scp, p) + build_speed(scp, {"v_max": p["v_max"], "window": [float(p["reference_switch"]), 1]})


def _m_speed_when_inside(rtn, a, n, p):
    idx = _inside(rtn, n, float(p["trigger_range"]), lo=0.0)  # the arrival node counts: contact speed
    return _result(*_worst(np.linalg.norm(rtn[:, 3:], axis=1) - float(p["v_max"]), idx), "mm/s", 1e3)


def _b_corridor_when_inside(scp, p):
    return _switch_koz(scp, p) + build_planar(scp, {"form": "corridor", "axes": p["axes"], "half_width": p["half_width"],
                                                    "window": [float(p["reference_switch"]), 1]})


def _m_corridor_when_inside(rtn, a, n, p):
    idx = _inside(rtn, n, float(p["trigger_range"]), lo=0.0)
    vals = np.max(np.abs(rtn[:, [AXES[x] for x in p["axes"]]]), axis=1) - float(p["half_width"])
    return _result(*_worst(vals, idx), "m")


# always closing: once inside trigger_range the range never grows from one node to the next.
# Reference: closing rate >= reference_rate (m/s) from the switch, as a non-convex row (r.v + m|r| <= 0).
def _b_always_closing(scp, p):
    n, nx = scp.n_time, scp.nx
    m = float(p.get("reference_rate", 2e-5))
    idx = [k for k in steps(n, [float(p["reference_switch"]), 1]) if k <= n - 3]

    def row(z, ps):
        x = ps @ z[:nx]
        r, v = x[:3], x[3:]
        rng = jnp.sqrt(jnp.sum(r ** 2) + 1e-8)
        return 1e3 * (jnp.dot(r, v) + m * rng) / (rng + 1.0)
    return _switch_koz(scp, p) + [_nonconvex("always_closing", idx, row)]


def _m_always_closing(rtn, a, n, p):
    rng = np.linalg.norm(rtn[:, :3], axis=1)
    idx = [k for k in range(n - 2) if rng[k] < float(p["trigger_range"])]
    vals = {k: rng[k + 1] - rng[k] for k in idx}
    return _result(*_worst(vals, idx), "m")


# average closing rate: from first entry inside `range` to the end, range_at_entry / time_left <= v_avg.
# Reference: be inside `range` by the node that leaves range / v_avg seconds (convex keep-in at one node).
def _b_avg_closing(scp, p):
    n, R, v = scp.n_time, float(p["range"]), float(p["v_avg"])
    kf = math.floor((1.0 - R / (v * TF_SEC)) * (n - 1)) / (n - 1)
    return build_keep_in(scp, {"radius": R, "at": kf, "label": "avg_closing_entry"})


def _m_avg_closing(rtn, a, n, p):
    R, v = float(p["range"]), float(p["v_avg"])
    rng = np.linalg.norm(rtn[:, :3], axis=1)
    inside = np.flatnonzero(rng < R)
    if inside.size == 0:
        return _result(1.0, None, "mm/s", 1e3)  # never inside: missed by a lot
    k0 = int(inside[0])
    avg = rng[k0] / ((n - 1 - k0) / (n - 1) * TF_SEC)
    return _result(avg - v, k0, "mm/s", 1e3)


# dwell: at least min_nodes consecutive nodes inside radius. Reference: keep-in over reference_window (convex).
def _b_dwell(scp, p):
    return build_keep_in(scp, {"radius": p["radius"], "window": p["reference_window"], "label": "dwell"})


def _m_dwell(rtn, a, n, p):
    inside = np.linalg.norm(rtn[:, :3], axis=1) < float(p["radius"])
    best = run = 0
    best_start = None
    for k in range(n):
        run = run + 1 if inside[k] else 0
        if run > best:
            best, best_start = run, k - run + 1
    return _result(float(int(p["min_nodes"]) - best), best_start, "nodes")


# burn spacing: consecutive non-zero burns at least min_gap nodes apart. Reference fixes the allowed steps
# (every min_gap-th node counted back from the arrival burn), convex like T09.
def _b_burn_spacing(scp, p):
    n, g = scp.n_time, int(p["min_gap"])
    zero = [k for k in range(n) if (n - 2 - k) % g != 0]
    return [_convex("burn_spacing", zero, lambda t: [scp.a[t] == 0])]


def _m_burn_spacing(rtn, a, n, p):
    g = int(p["min_gap"])
    burns = np.flatnonzero(np.linalg.norm(a, axis=1) > 1e-6)
    if burns.size < 2:
        return _result(-float(g), None, "nodes")
    gaps = np.diff(burns)
    j = int(np.argmin(gaps))
    return _result(float(g - gaps[j]), int(burns[j + 1]), "nodes")


# relative budget: delta-v from `from` to the end <= frac x total. Non-convex as stated; the reference imposes the
# convex restriction sum_after <= frac x total_ref with total_ref the unconstrained solve's total (any solution
# spends at least that, so the restriction implies the rule).
def _b_relative_budget(scp, p):
    idx = steps(scp.n_time, [float(p["from"]), 1])
    B = float(p["frac"]) * float(p["total_ref"])
    return [_convex("relative_budget", [idx[0]], lambda t: [cp.sum(cp.hstack([cp.norm(scp.a[k]) for k in idx])) <= B])]


def _m_relative_budget(rtn, a, n, p):
    mag = np.linalg.norm(a, axis=1)
    idx = steps(n, [float(p["from"]), 1])
    return _result(mag[idx].sum() - float(p["frac"]) * mag.sum(), idx[0], "mm/s", 1e3)


# plume: no braking burn (component of dv away from the target) while inside trigger_range; a burn at the target
# itself (range < 1 cm) is exempt. Non-convex (bilinear) row from the switch.
def _b_plume(scp, p):
    n, nx = scp.n_time, scp.nx
    idx = [k for k in steps(n, [float(p["reference_switch"]), 1]) if k <= n - 3]

    def row(z, ps):
        r = (ps @ z[:nx])[:3]
        dv = z[nx:nx + 3]
        return 1e3 * jnp.dot(dv, r) / (jnp.sqrt(jnp.sum(r ** 2) + 1e-8) + 1.0)
    return _switch_koz(scp, p) + [_nonconvex("plume", idx, row, coast=False)]


def _m_plume(rtn, a, n, p):
    idx = _inside(rtn, n, float(p["trigger_range"]))
    vals = {k: float(np.dot(a[k], rtn[k, :3]) / np.linalg.norm(rtn[k, :3])) for k in idx}
    return _result(*_worst(vals, idx), "mm/s", 1e3)



# circumnavigate: the chaser goes all the way around the target, seen in the orbital plane, inside the window.
# Measure: the unwrapped in-plane angle atan2(R, T) at the window's nodes spans at least 360 x turns degrees, in
# either sense; the window needs a node spacing well under half a turn. Reference: a sufficient condition, one
# half-space per node (linear) whose in-plane normal follows a natural 2:1 relative ellipse, one turn per orbit
# against the sense of orbital motion, starting at reference_phase_deg (90 = behind the target, then below it).
def _circ_dir(p, k, n):
    phi = math.radians(float(p.get("reference_phase_deg", 90.0))) + 2 * math.pi * ORBITS * (_fr(k, n) - float(p["window"][0]))
    v = np.array([0.5 * math.cos(phi), -math.sin(phi), 0.0])
    return v / np.linalg.norm(v)


def _b_circumnavigate(scp, p):
    n, d = scp.n_time, float(p.get("reference_min_dist", 10.0))
    return [_convex(f"circumnavigate_{k}", [k], lambda t, s_=_circ_dir(p, k, n): [s_ @ _pos(scp, t) >= d])
            for k in steps(n, p.get("window"))]


def _m_circumnavigate(rtn, a, n, p):
    idx = steps(n, p.get("window"))
    th = np.unwrap(np.arctan2(rtn[idx, 0], rtn[idx, 1]))
    swept = math.degrees(float(th.max() - th.min()))
    return _result(360.0 * float(p.get("turns", 1)) - swept, idx[-1], "deg")



# more state-triggered rules (2026-11-13). References use the same time-based sufficient condition as the others:
# stay outside the trigger range until reference_switch, then obey the rule to the end.
# burn_cap_when_inside: every burn fired at a node inside trigger_range is at most `value` (the burn at the target counts).
def _b_burn_cap_when_inside(scp, p):
    return _switch_koz(scp, p) + build_maneuver(scp, {"kind": "cap", "value": p["value"], "window": [float(p["reference_switch"]), 1]})


def _m_burn_cap_when_inside(rtn, a, n, p):
    idx = [k for k in _inside(rtn, n, float(p["trigger_range"]), lo=0.0) if k < len(a)]
    return _result(*_worst(np.linalg.norm(a, axis=1) - float(p["value"]), idx), "mm/s", 1e3)


# budget_when_inside: the delta-v fired at nodes inside trigger_range sums to at most `budget` (the burn at the target counts).
def _b_budget_when_inside(scp, p):
    return _switch_koz(scp, p) + build_budget(scp, {"budget": p["budget"], "windows": [[float(p["reference_switch"]), 1]]})


def _m_budget_when_inside(rtn, a, n, p):
    idx = [k for k in _inside(rtn, n, float(p["trigger_range"]), lo=0.0) if k < len(a)]
    mag = np.linalg.norm(a, axis=1)
    return _result(float(sum(mag[k] for k in idx)) - float(p["budget"]), idx[0] if idx else None, "mm/s", 1e3)


# halfspace_when_inside: on the side normal . r >= offset at every node inside trigger_range. Reference: stay outside
# the trigger range before and after reference_window, and keep to that side during it (sufficient, not necessary).
def _b_halfspace_when_inside(scp, p):
    w0, w1 = (float(x) for x in p["reference_window"])
    out = build_planar(scp, {"form": "halfspace", "normal": p["normal"], "offset": p.get("offset", 0.0), "window": [w0, w1],
                             "label": "halfspace_when_inside"})
    out += build_keep_out(scp, {"radius": p["trigger_range"], "window": [0, w0 - 0.001], "label": "ref_before_koz"})
    out += build_keep_out(scp, {"radius": p["trigger_range"], "window": [w1 + 0.001, 1], "label": "ref_after_koz"})
    return out


def _m_halfspace_when_inside(rtn, a, n, p):
    nv, idx = unit(p["normal"]), _inside(rtn, n, float(p["trigger_range"]))
    vals = {k: float(p.get("offset", 0.0)) - float(nv @ rtn[k, :3]) for k in idx}
    return _result(*_worst(vals, idx), "m")


MISC_BUILD = {
    "rotating_cone": _b_rotating_cone, "rotating_halfspace": _b_rotating_halfspace, "rotating_koz_cone": _b_rotating_koz_cone,
    "shrinking_koz": _b_shrinking_koz, "cone_when_inside": _b_cone_when_inside, "speed_when_inside": _b_speed_when_inside,
    "corridor_when_inside": _b_corridor_when_inside, "always_closing": _b_always_closing, "avg_closing": _b_avg_closing,
    "dwell": _b_dwell, "burn_spacing": _b_burn_spacing, "relative_budget": _b_relative_budget, "plume": _b_plume,
    "circumnavigate": _b_circumnavigate, "burn_cap_when_inside": _b_burn_cap_when_inside,
    "budget_when_inside": _b_budget_when_inside, "halfspace_when_inside": _b_halfspace_when_inside,
}
MISC_MEASURE = {
    "rotating_cone": _m_rotating_cone, "rotating_halfspace": _m_rotating_halfspace, "rotating_koz_cone": _m_rotating_koz_cone,
    "shrinking_koz": _m_shrinking_koz, "cone_when_inside": _m_cone_when_inside, "speed_when_inside": _m_speed_when_inside,
    "corridor_when_inside": _m_corridor_when_inside, "always_closing": _m_always_closing, "avg_closing": _m_avg_closing,
    "dwell": _m_dwell, "burn_spacing": _m_burn_spacing, "relative_budget": _m_relative_budget, "plume": _m_plume,
    "circumnavigate": _m_circumnavigate, "burn_cap_when_inside": _m_burn_cap_when_inside,
    "budget_when_inside": _m_budget_when_inside, "halfspace_when_inside": _m_halfspace_when_inside,
}


TYPES = {
    "T01": ("Keep-out zone", build_keep_out, measure_keep_out),
    "T02": ("Keep-in region", build_keep_in, measure_keep_in),
    "T03": ("Waypoint", build_waypoint, measure_waypoint),
    "T04": ("Planar bounds", build_planar, measure_planar),
    "T05": ("Approach cone", build_cone, measure_cone),
    "T06": ("Speed limit", build_speed, measure_speed),
    "T07": ("Maneuver magnitude", build_maneuver, measure_maneuver),
    "T08": ("Delta-v budget", build_budget, measure_budget),
    "T09": ("Thrust schedule", build_thrust, measure_thrust),
    "T10": ("Misc", build_misc, measure_misc),
}

# Scenario-wide requirement the solver runtime adds to every scenario (ScenarioSCP.scenario_requirements):
# at least 5 m from the target up to 80% of the trajectory. The checker confirms the runtime matches.
SCENARIO_KOZ = {"radius": 5.0, "window": [0.0, 0.8]}


def measure_scenario_koz(rtn, a, n):
    return measure_keep_out(rtn, a, n, SCENARIO_KOZ)


GOALS = {  # end state ROE for each scenario goal; start is always [0, -100, 0, 0, 0, 0]
    "dock": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "pass_by": [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
    "reach_50_ahead": [0.0, 50.0, 0.0, 0.0, 0.0, 0.0],
    "return_start": [0.0, -100.0, 0.0, 0.0, 0.0, 0.0],
    "end_10_behind": [0.0, -10.0, 0.0, 0.0, 0.0, 0.0],
    "end_30_ahead": [0.0, 30.0, 0.0, 0.0, 0.0, 0.0],
}
