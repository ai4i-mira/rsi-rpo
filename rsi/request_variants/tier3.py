"""New values for the requests whose numbers are not a direct copy of the reference constraints.

Tier-3 requests (C) state approximate or physical quantities; the mapping grades each at a hand-chosen reading. Each
rule below draws new nominal values (the numbers the text says) and derives the reference constraints with the same
rule the base request used (documented in rsi/prompt_design/candidates/tier3.json, `approx` and `translation`):
an approximate value is graded at the same fraction of the nominal as in the base (e.g. "about 25 m" graded from
20 m in -> "about 40 m" graded from 32 m in); derived quantities use the same formula (C06 per-burn cap F t / m, C07
rocket equation). Time windows stay as in the base, except for the requests whose only quantities are times
(C04 contact passes, C05 eclipses, P25 burn windows), whose windows are recomputed on the node grid the same way.

Each function: (base constraints, rng) -> (constraints, stated), stated = [(what, nominal value, unit)].
"""
import copy
import math

NODES = 75
ORBIT_MIN = 27522.0 / 5 / 60  # 91.74 min
NODE_MIN = 27522.0 / 74 / 60


def pick(rng, options):
    return rng.choice(options)


def deep(cons):
    return copy.deepcopy(cons)


def runs(flags):
    """Maximal runs [a, b] of node indices where flags[k] is True."""
    out, start = [], None
    for k, f in enumerate(flags + [False]):
        if f and start is None:
            start = k
        elif not f and start is not None:
            out.append([start, k - 1])
            start = None
    return out


def node_windows(node_runs):
    """Fraction windows that select exactly these node runs under constraint_library.steps()."""
    return [[round(max(a - 0.4, 0) / (NODES - 1), 4), round(min(b + 0.4, NODES - 1) / (NODES - 1), 4)]
            for a, b in node_runs]


def in_orbit_window(k, centre_min, width_min):
    t = k * NODE_MIN
    phase = t % ORBIT_MIN
    return abs(phase - centre_min) <= width_min / 2 + 1e-9


def C01(c, rng):
    L, W = pick(rng, [30, 35, 45, 50]), pick(rng, [6, 8, 12, 14])
    c = deep(c)
    c[0]["params"]["semi_axes"] = [L / 2 + 3, W / 2 + 3, W / 2 + 3]  # base: 40 x 10 m arrays -> (23, 8, 8)
    return c, [("array span", L, "m"), ("array width", W, "m")]


def C02(c, rng):
    A, U, C = pick(rng, [15, 20, 30, 35]), pick(rng, [5, 6, 10, 12]), pick(rng, [12, 18, 20, 25])
    r = round(0.8 * C)  # base: "about 15 m" graded at 12 m
    c = deep(c)
    c[0]["params"]["radius"] = r
    c[1]["params"]["radius"], c[1]["params"]["center"] = r, [U, A, 0]
    return c, [("satellite ahead", A, "m"), ("satellite above", U, "m"), ("clearance", C, "m")]


def C03(c, rng):
    R = pick(rng, [18, 20, 22, 25, 28, 32, 35, 38, 40, 45])
    c = deep(c)
    c[0]["params"]["radius"], c[1]["params"]["radius"] = round(R * 7 / 6), round(R * 5 / 6)  # base 30 -> 35 / 25
    return c, [("circumnavigation radius", R, "m")]


def C04(c, rng):
    D, ctr = pick(rng, [6, 10, 12, 14, 16]), pick(rng, [15, 25, 30, 35, 40])
    allowed = [in_orbit_window(k, ctr, D) for k in range(NODES)]
    c = deep(c)
    c[0]["params"]["windows"] = node_windows(runs([not f for f in allowed]))  # coast outside contact
    return c, [("contact duration", D, "min"), ("contact centre after orbit start", ctr, "min")]


def C05(c, rng):
    E, ctr = pick(rng, [25, 30, 40, 45]), pick(rng, [45, 50, 55, 65, 70])
    eclipse = [in_orbit_window(k, ctr, E) for k in range(NODES)]
    c = deep(c)
    c[0]["params"]["windows"] = node_windows(runs(eclipse))  # coast during eclipse
    return c, [("eclipse duration", E, "min"), ("eclipse centre after orbit start", ctr, "min")]


def C06(c, rng):
    m, F, t = pick(rng, [100, 120, 180, 200]), pick(rng, [15, 18, 25, 30]), pick(rng, [8, 12, 15])
    c = deep(c)
    c[0]["params"]["value"] = round(F * 1e-3 * t / m, 6)  # base: 22 mN x 10 s / 150 kg = 1.47 mm/s
    return c, [("mass", m, "kg"), ("thrust", F, "mN"), ("max burn duration", t, "s")]


def C07(c, rng):
    g, isp, m = pick(rng, [0.15, 0.25, 0.3]), pick(rng, [60, 65, 75, 80]), pick(rng, [120, 180, 200])
    c = deep(c)
    c[0]["params"]["budget"] = round(isp * 9.81 * math.log(m / (m - g / 1000)), 7)  # rocket equation per orbit
    return c, [("propellant per orbit", g, "g"), ("Isp", isp, "s"), ("mass", m, "kg")]


def C08(c, rng):
    th, R = pick(rng, [8, 12, 15, 20]), pick(rng, [20, 30, 35, 40])
    c = deep(c)
    c[0]["params"]["half_angle_deg"], c[0]["params"]["trigger_range"] = th, round(0.8 * R)  # base 25 -> 20
    return c, [("camera half-angle", th, "deg"), ("acquisition range", R, "m")]


def C09(c, rng):
    R = pick(rng, [25, 30, 35, 40, 45, 55, 60, 65, 70, 80])
    c = deep(c)
    c[0]["params"]["trigger_range"] = round(0.8 * R)  # base 50 -> 40
    return c, [("acquisition range", R, "m")]


def C10(c, rng):
    th, s, R = pick(rng, [10, 12, 20]), pick(rng, [15, 25, 30]), pick(rng, [25, 35, 40])
    c = deep(c)
    c[0]["params"]["trigger_range"] = round(R * 5 / 6)  # base 30 -> 25
    c[1]["params"]["half_angle_deg"], c[1]["params"]["standoff"] = th, s
    return c, [("cone half-angle", th, "deg"), ("cone entry distance", s, "m"), ("plume rule range", R, "m")]


def C11(c, rng):
    r, d = pick(rng, [6, 8, 9, 11, 12, 14, 15]), pick(rng, [0.75, 1.25, 1.5])
    n = math.ceil(0.8 * d * ORBIT_MIN / NODE_MIN - 1e-9)  # base: about 1 orbit graded at 0.8 orbit = 12 nodes
    c = deep(c)
    c[0]["params"]["radius"], c[0]["params"]["min_nodes"] = round(1.2 * r), n  # base 10 -> 12
    c[0]["params"]["reference_window"] = [0.4, round(0.4 + (n - 1 + 0.4) / (NODES - 1), 4)]
    return c, [("dwell radius", r, "m"), ("dwell duration", d, "orbit")]


def C12(c, rng):
    d, v, w = pick(rng, [6, 12, 15]), pick(rng, [6, 8, 12, 15]), pick(rng, [0.3, 0.4, 0.75, 1])
    c = deep(c)
    for x in c:
        x["params"]["trigger_range"] = round(0.8 * d)  # base 10 -> 8
    c[0]["params"]["v_max"], c[1]["params"]["half_width"] = round(v / 6000, 6), w
    return c, [("final stretch", d, "m"), ("speed limit", v, "cm/min"), ("lateral offset", w, "m")]


def C13(c, rng):
    b, h = pick(rng, [3, 4, 6, 7, 8]), pick(rng, [12, 15, 18, 22, 25, 30])
    c = deep(c)
    q = c[0]["params"]["points"][0]
    q["point"], q["eps"] = [0, -h, 0], round(0.6 * b, 1)  # base box 5 m -> 3 m tolerance
    return c, [("box size", b, "m"), ("hold distance behind", h, "m")]


def C14(c, rng):
    D, w = pick(rng, [35, 40, 45, 55, 60, 65, 70]), pick(rng, [0.5, 1.5, 2])
    c = deep(c)
    q = c[0]["params"]["points"][0]
    q["point"], q["eps"] = [0, -D, 0], round(0.1 * D, 1)  # base 50 m -> 5 m
    c[1]["params"]["half_width"] = round(1.5 * w, 2)  # base "a metre or so" -> 1.5 m
    return c, [("hold distance behind", D, "m"), ("corridor half-width", w, "m")]


def C15(c, rng):
    r = pick(rng, [8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 22, 25])
    c = deep(c)
    c[0]["params"]["radius"] = r
    return c, [("minimum distance", r, "m")]


def C16(c, rng):
    d, r = pick(rng, [8, 9, 12, 14, 15]), pick(rng, [5, 6, 7, 9, 10])
    c = deep(c)
    c[0]["params"]["radius"], c[0]["params"]["center"] = r, [0, d, 0]
    c[1]["params"]["radius"], c[1]["params"]["center"] = r, [0, -d, 0]
    return c, [("debris offset", d, "m"), ("clearance", r, "m")]


def C17(c, rng):
    s, th, v = pick(rng, [4, 5, 8, 10]), pick(rng, [8, 12, 15]), pick(rng, [12, 15, 24])
    c = deep(c)
    c[0]["params"]["standoff"], c[0]["params"]["half_angle_deg"] = s, th
    c[1]["params"]["v_max"] = round(v / 6000, 6)
    return c, [("approach start below", s, "m"), ("cone half-angle", th, "deg"), ("speed limit", v, "cm/min")]


def C18(c, rng):
    D, K = pick(rng, [20, 25, 28, 32, 35, 40]), pick(rng, [15, 18, 22, 25, 30])
    if K >= D:
        K = 15
    c = deep(c)
    pts = c[0]["params"]["points"]
    pts[0]["point"], pts[1]["point"] = [D, 0, 0], [-D, 0, 0]
    c[1]["params"]["radius"] = round(0.75 * K)  # base 20 -> 15
    return c, [("survey point offset", D, "m"), ("keep-out", K, "m")]


def C19(c, rng):
    S, th = pick(rng, [10, 12, 18, 20, 22, 25]), pick(rng, [8, 12, 15])
    c = deep(c)
    c[0]["params"]["radius"], c[1]["params"]["half_angle_deg"] = round(0.8 * S), th  # base 15 -> 12
    return c, [("sweep radius", S, "m"), ("cone half-angle", th, "deg")]


def C20(c, rng):
    x = pick(rng, [24, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90])
    c = deep(c)
    c[0]["params"]["min_gap"] = math.ceil(0.75 * x / NODE_MIN - 1e-9)  # base about 20 min -> 15 min -> 3 nodes
    return c, [("cooldown", x, "min")]


def C21(c, rng):
    p = pick(rng, [12, 14, 15, 16, 18, 20, 22, 24, 25, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 45, 46, 48, 50])
    c = deep(c)
    c[0]["params"]["frac"] = round(1.2 * p / 100, 3)  # base roughly a third (0.33) graded at 0.4
    return c, [("share of total delta-v after the midpoint", p, "%")]


def C22(c, rng):
    th, R = pick(rng, [20, 25, 35, 40]), pick(rng, [40, 50, 70, 80])
    c = deep(c)
    c[0]["params"]["half_angle_deg"], c[0]["params"]["trigger_range"] = th, round(R * 5 / 6)  # base 60 -> 50
    return c, [("camera half-angle", th, "deg"), ("acquisition range", R, "m")]


def C23(c, rng):
    R, v = pick(rng, [25, 28, 30, 32, 35, 40, 42, 45, 48, 50, 55, 60]), pick(rng, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    rr = round(0.875 * R)  # base about 40 m graded from 35 m
    c = deep(c)
    c[0]["params"]["range"], c[0]["params"]["v_avg"] = rr, round(1.2 * v / 6000, 6)  # base 10 cm/min -> 2 mm/s
    c[1]["params"]["trigger_range"] = rr
    return c, [("start range", R, "m"), ("average closing rate", v, "cm/min")]


def C24(c, rng):
    D = pick(rng, [25, 30, 35, 40, 45, 55, 60, 65, 70, 75])
    c = deep(c)
    c[0]["params"]["points"][0]["point"] = [0, D, 0]
    return c, [("hold point ahead", D, "m")]


def C25(c, rng):
    K, cap = pick(rng, [20, 30, 35, 40]), pick(rng, [1, 2, 2.5])
    c = deep(c)
    c[0]["params"]["radius"] = round(0.8 * K)  # base about 25 -> 20
    c[2]["params"]["value"] = cap / 1000
    return c, [("minimum distance", K, "m"), ("max single burn", cap, "mm/s")]


def P25(c, rng):
    p = pick(rng, [4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 25])
    c = deep(c)
    c[0]["params"]["windows"] = [[round(p / 100 + 0.01, 4), round(1 - p / 100 - 0.01, 4)]]  # base 10% -> [0.11, 0.89]
    return c, [("burn window at each end", p, "%")]


RULES = {k: v for k, v in dict(globals()).items() if len(k) == 3 and k[0] in "CP" and k[1:].isdigit() and callable(v)}
