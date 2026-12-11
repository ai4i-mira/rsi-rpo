"""Variant pool of the 80 training requests: same constraint types and time windows, new values, new wording.

  python rsi/request_variants/build.py sample       --out rsi/request_variants/pool   (all 80, 10 each)
  python rsi/request_variants/build.py feasibility  rsi/request_variants/pool          (solver, hours)
  python rsi/request_variants/build.py write        rsi/request_variants/pool          (texts, Sonnet)
  python rsi/request_variants/build.py check        rsi/request_variants/pool          (checks, Sonnet)
  python rsi/request_variants/build.py rewrite      rsi/request_variants/pool          (one more try for texts
                                                                                              that failed; then check)
  python rsi/request_variants/build.py export       rsi/request_variants/pool          (prompts + mapping)

Rules (design choices, see README.md):
- Requests with explicit numbers (campaign and setG, ids P and G) get new values for every stated quantity, from the
  value lists in VALUES (the ranges the pool already uses for that kind). Time windows stay as in the base request.
- Tier-3 requests (C) keep their values: their approximate bands were calibrated by hand; their variants change wording
  only, and must repeat every number of the base text.
- A variant is never equal to a validation or test request (goal and constraints), and never repeats another variant.
- Reference-only parameters: reference_switch is retried over the values the pool uses; total_ref depends only on the
  goal and stays.
Checks (all must pass): solver (feasible, every constraint binding and needed, not parked); every stated number in the
text; word 4-gram overlap with every validation and test request <= 0.3; blind reading by Sonnet agrees on goal,
constraint kinds and values.
"""
import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variants as V  # noqa: E402  (pilot helpers: solver driver, blind reading, overlap, units)
import tier3  # noqa: E402  (value rules for tier-3 requests and the time-only P25)

STYLES = [
    "terse command",
    "hardware or operations reason first, then the limit",
    "short mission context",
    "limit stated first, goal last",
    "polite request",
    "requirements list in one sentence",
    "ground-controller voice",
    "phrased as a ceiling or prohibition (never, no more than)",
    "units written out in words (metres, degrees, millimetres per second, minutes)",
    "engineering specification",
]
KIND_NAMES = {"T01": "keep_out", "T02": "keep_in", "T03": "waypoint", "T04": "halfspace_or_corridor",
              "T05": "approach_cone", "T06": "speed_limit_window", "T07": "thrust_cap", "T08": "delta_v_budget",
              "T09": "coast", "speed_when_inside": "speed_limit_when_close", "cone_when_inside": "cone_when_close",
              "corridor_when_inside": "corridor_when_close"}
WRITER_MODEL = "claude-sonnet-5-5"


def kind_name(c):
    k = c["params"].get("kind")
    return KIND_NAMES.get(k, k) if c["type"] == "T10" else KIND_NAMES[c["type"]]


# ---------------------------------------------------------------- values
def other(rng, options, base):
    return rng.choice([o for o in options if abs(o - base) > 1e-9] or options)


def vary(c, rng, text):
    """New params for one constraint and the values the text must state: [(what, value, unit)]."""
    p, t, k = dict(c["params"]), c["type"], c["params"].get("kind")
    st = []
    if t == "T01":
        if "semi_axes" in p:
            L, S = other(rng, [25, 30, 35, 45, 50], p["semi_axes"][0]), other(rng, [6, 8, 12], p["semi_axes"][1])
            p["semi_axes"], p["tilt_deg"] = [L, S, S], other(rng, [15, 20, 25, 35, 40, 45], p["tilt_deg"])
            st += [("long semi-axis", L, "m"), ("short semi-axes", S, "m"), ("tilt", p["tilt_deg"], "deg")]
        else:
            p["radius"] = other(rng, [15, 18, 20, 22, 25, 28, 32, 35, 38, 40, 45], p["radius"])
            st.append(("keep-out radius", p["radius"], "m"))
    elif t == "T02":
        p["radius"] = other(rng, [4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 18, 20] if p["radius"] <= 10 else [15, 20, 22, 25, 28, 32, 35, 38, 40, 45], p["radius"])
        st.append(("keep-in radius", p["radius"], "m"))
    elif t == "T03":
        pts = []
        for q in p["points"]:
            q = dict(q)
            q["point"] = [0 if x == 0 else math.copysign(other(rng, [10, 15, 20, 25, 30, 35, 40], abs(x)), x)
                          for x in q["point"]]
            q["eps"] = other(rng, [1, 2, 3] if q["eps"] <= 1 else [3, 4, 6], q["eps"])
            pts.append(q)
            st += [("waypoint offset", abs(x), "m") for x in q["point"] if x] + [("waypoint tolerance", q["eps"], "m")]
        p["points"] = pts
    elif t == "T04":
        if p.get("form") == "corridor":
            p["half_width"] = other(rng, [0.75, 1, 1.25, 1.5], p["half_width"])
            st.append(("corridor width", 2 * p["half_width"], "m"))
        else:
            p["offset"] = other(rng, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14] if p["offset"] <= 10 else [10, 12, 14, 15, 16, 18, 22, 24, 25, 26, 28, 30, 35], p["offset"])
            st.append(("offset", p["offset"], "m"))
    elif t == "T05":
        p["half_angle_deg"] = other(rng, [6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 25, 28, 30], p["half_angle_deg"])
        st.append(("cone half-angle", p["half_angle_deg"], "deg"))
        if "standoff" in p:
            p["standoff"] = other(rng, [15, 20, 25, 30, 35, 40], p["standoff"])
            st.append(("approach start distance", p["standoff"], "m"))
    elif t == "T06":
        opts = [0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.2, 1.25, 1.4, 1.5, 1.75, 2, 2.5] if p.get("component") else [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.5, 5, 5.5, 6]
        v = other(rng, opts, p["v_max"] * 1000)
        p["v_max"] = v / 1000
        st.append(("speed limit", v, "mm/s"))
    elif t == "T07":
        v = other(rng, [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1] if p["value"] <= 0.001 else [1, 1.2, 1.5, 1.8, 2.2, 2.5, 3, 3.5, 4, 4.5], p["value"] * 1000)
        p["value"] = v / 1000
        st.append(("per-burn cap", v, "mm/s"))
    elif t == "T08":
        v = other(rng, [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.62, 0.65, 0.68, 0.7, 0.72, 0.75, 0.78, 0.82, 0.85, 0.88, 0.9, 0.92, 0.95, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2, 2.2, 2.5], p["budget"] * 1000)
        p["budget"] = v / 1000
        st.append(("delta-v budget", v, "mm/s"))
    elif t == "T09":
        pass  # windows only
    elif k == "out_of_plane":
        p["min_offset"] = other(rng, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25], p["min_offset"])
        st.append(("out-of-plane offset", p["min_offset"], "m"))
    elif k == "burn_spacing":
        base_min = next((float(x) for x in re.findall(r"(\d+) minutes", text)), p["min_gap"] * NODE_MIN)
        m = other(rng, [16, 18, 20, 22, 24, 25, 27, 28, 30, 32, 33, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70], base_min)
        p["min_gap"] = math.ceil(m / NODE_MIN - 1e-9)
        st.append(("minimum time between burns", m, "min"))
    elif k == "always_closing":
        p["trigger_range"] = other(rng, [15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80], p["trigger_range"])
        st.append(("trigger range", p["trigger_range"], "m"))
    elif k == "corridor_when_inside":
        p["half_width"] = other(rng, [0.4, 0.5, 0.75, 1, 1.25, 1.5], p["half_width"])
        p["trigger_range"] = other(rng, [8, 10, 12, 15, 20], p["trigger_range"])
        st += [("offset limit from the axis", p["half_width"], "m"), ("trigger range", p["trigger_range"], "m")]
    elif k == "cone_when_inside":
        p["half_angle_deg"] = other(rng, [10, 12, 15, 20, 25, 30, 35], p["half_angle_deg"])
        p["trigger_range"] = other(rng, [15, 20, 25, 30, 40, 50], p["trigger_range"])
        st += [("cone half-angle", p["half_angle_deg"], "deg"), ("trigger range", p["trigger_range"], "m")]
    elif k == "speed_when_inside":
        v = other(rng, [6, 9, 10, 12, 15, 18, 20, 24], round(p["v_max"] * 6000))
        p["v_max"], p["trigger_range"] = round(v / 6000, 6), other(rng, [6, 8, 10, 12, 15, 18, 20, 25],
                                                                   p["trigger_range"])
        st += [("speed limit", v, "cm/min"), ("trigger range", p["trigger_range"], "m")]
    elif k == "relative_budget":
        p["frac"] = other(rng, [0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 0.34, 0.36, 0.38, 0.4, 0.45, 0.5], p["frac"])
        pct = round(100 * (1 - p["frac"])) if "at least" in text else round(100 * p["frac"])
        st.append(("share of total delta-v", pct, "%"))
    else:
        raise ValueError(f"no rule for {t} {k}")
    return {**c, "params": p}, st


NODE_MIN = V.NODE_MIN


def cmd_sample(a):
    m, held = V.mapping(), V.held_out_constraints()
    base_ids = [p["id"] for p in V.load(V.SPLIT / "training.json")]
    rng = random.Random(a.seed)
    specs = []
    for bid in base_ids:
        base = m[bid]
        wording_only = bid[0] == "C" or all(c["type"] == "T09" for c in base["constraints"])
        seen = set()
        for k in range(a.n):
            for _ in range(500):
                if wording_only:
                    cons, stated = base["constraints"], [("base number", x, "") for x in V.numbers(base["prompt"])]
                    break
                cons, stated = [], []
                for c in base["constraints"]:
                    c2, st = vary(c, rng, base["prompt"])
                    cons.append(c2)
                    stated += st
                if bid == "P32":  # annulus: inner (keep-out) radius below the outer (keep-in) one
                    inner = rng.choice([8, 10, 12, 15, 18, 22, 25])
                    outer = inner + rng.choice([5, 8, 10, 12, 15])
                    cons[0]["params"]["radius"], cons[1]["params"]["radius"] = outer, inner
                    stated = [("inner radius", inner, "m"), ("outer radius", outer, "m")]
                key = V.canon(cons) + json.dumps(stated)
                if key in seen or (base["goal"], V.canon(cons)) in held or V.canon(cons) == V.canon(base["constraints"]):
                    continue
                seen.add(key)
                break
            else:
                print(f"{bid}: only {k} distinct variants possible")
                break
            specs.append({"id": f"{bid}-v{k + 1:02d}", "base": bid, "goal": base["goal"], "types": base["types"],
                          "constraints": cons, "stated": stated, "wording_only": wording_only,
                          "style": STYLES[k % len(STYLES)], "base_prompt": base["prompt"]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V.write(out / "specs.json", {"seed": a.seed, "variants": specs})
    print(f"{len(specs)} variants of {len(base_ids)} requests -> {out / 'specs.json'}")


def draw(bid, base, rng, held, seen):
    """One new (constraints, stated) for a base request, or None when no new distinct draw exists."""
    for _ in range(500):
        if bid in tier3.RULES:
            cons, stated = tier3.RULES[bid](base["constraints"], rng)
        else:
            cons, stated = [], []
            for c in base["constraints"]:
                c2, st = vary(c, rng, base["prompt"])
                cons.append(c2)
                stated += st
            if bid == "P32":
                inner = rng.choice([8, 10, 12, 15, 18, 22, 25])
                outer = inner + rng.choice([5, 8, 10, 12, 15])
                cons[0]["params"]["radius"], cons[1]["params"]["radius"] = outer, inner
                stated = [("inner radius", inner, "m"), ("outer radius", outer, "m")]
        key = V.canon(cons) + json.dumps(stated)
        if key in seen or (base["goal"], V.canon(cons)) in held or V.canon(cons) == V.canon(base["constraints"]):
            continue
        seen.add(key)
        return cons, stated
    return None


def cmd_extend(a):
    """Every base request gets --candidates numeric variants (new values + new wording): tier-3 and time-only
    requests replace their wording-only variants; the others get extra candidates so that, after the solver,
    `export` can keep --keep per request."""
    folder = Path(a.folder)
    specs = V.load(folder / "specs.json")
    texts_path = folder / "texts.json"
    texts = V.load(texts_path) if texts_path.exists() else {}
    m, held = V.mapping(), V.held_out_constraints()
    keep = [v for v in specs["variants"] if not v["wording_only"]]
    dropped = [v["id"] for v in specs["variants"] if v["wording_only"]]
    for vid in dropped:
        texts.pop(vid, None)
    added = 0
    for bid in [p["id"] for p in V.load(V.SPLIT / "training.json")]:
        base = m[bid]
        mine = [v for v in keep if v["base"] == bid]
        seen = {V.canon(v["constraints"]) + json.dumps(v["stated"]) for v in mine}
        rng = random.Random(f"{a.seed}-{bid}")
        k = max([int(v["id"].split("-v")[1]) for v in mine] + [0])
        target = a.candidates
        if a.short_target and sum(passes(folder / "feasibility", v["id"]) for v in mine) < a.keep:
            target = a.short_target  # requests short of --keep solver-valid variants get more candidates
        elif a.short_target:
            continue
        while len(mine) < target:
            got = draw(bid, base, rng, held, seen)
            if got is None:
                print(f"{bid}: only {len(mine)} distinct candidates")
                break
            k += 1
            v = {"id": f"{bid}-v{k:02d}", "base": bid, "goal": base["goal"], "types": base["types"],
                 "constraints": got[0], "stated": got[1], "wording_only": False,
                 "style": STYLES[(k - 1) % len(STYLES)], "base_prompt": base["prompt"]}
            mine.append(v)
            keep.append(v)
            added += 1
    specs["variants"] = keep
    V.write(folder / "specs.json", specs)
    if dropped:  # texts.json is only rewritten when wording-only texts were removed
        V.write(texts_path, texts)
    print(f"{added} candidates added; {len(keep)} in total")


# ---------------------------------------------------------------- feasibility
def cmd_feasibility(a):
    folder = Path(a.folder)
    specs = V.load(folder / "specs.json")
    variants = specs["variants"]
    out, mp = folder / "feasibility", folder / "mapping.json"

    def dump():
        V.write(mp, {"_doc": "Reference constraints of the variants (generated by build.py; do not edit).",
                     "prompts": [{"id": v["id"], "types": v["types"], "goal": v["goal"], "source": v["base"],
                                  "prompt": v.get("text", ""), "constraints": v["constraints"]} for v in variants]})

    todo = [v for v in variants if not v["wording_only"] and v.get("feasibility") is None]
    for v in variants:
        if v["wording_only"]:
            v["feasibility"] = "base request (wording only)"
    for attempt, sw in enumerate([None] + V.SWITCHES[1:]):
        if not todo:
            break
        for v in todo:
            for c in v["constraints"]:
                if sw is not None and "reference_switch" in c["params"]:
                    c["params"]["reference_switch"] = sw
        dump()
        V.run_check([v["id"] for v in todo], mp, out, a.jobs)
        left = []
        for v in todo:
            v["feasibility"] = V.verdict(out, v["id"])
            if not passes(out, v["id"]) and any("reference_switch" in c["params"] for c in v["constraints"]):
                left.append(v)
        print(f"attempt {attempt + 1}: {len(todo) - len(left)} of {len(todo)} settled", flush=True)
        V.write(folder / "specs.json", specs)
        todo = left
    dump()
    V.write(folder / "specs.json", specs)
    good = sum(isinstance(v["feasibility"], str) or passes(out, v["id"]) for v in variants)
    print(f"{good} of {len(variants)} variants pass the solver checks")


def passes(out, vid):
    """Solver rule (the one the base requests satisfy): feasible, not parked, and every constraint either binds on
    its own (the unconstrained solution violates it) or is needed next to the others (leaving it out violates it)."""
    f = Path(out) / f"{vid}.json"
    if not f.exists():
        return False
    d = V.load(f)
    v = d["verdict"]
    return bool(v["feasible"]) and not v["parked"] and all(c["binds"] or c["needed"] is True for c in d["per_constraint"])


POOL_FEAS = {"folder": None}


def solver_ok(v):
    if v.get("wording_only") or isinstance(v.get("feasibility"), str):
        return True
    return POOL_FEAS["folder"] is not None and passes(POOL_FEAS["folder"], v["id"])


# ---------------------------------------------------------------- writing
WRITER = """You write requests for a spacecraft rendezvous trajectory planner, the way an operator or engineer would.
For each item below, write ONE new request that asks for exactly the same things as the original request, with the
changes listed, in the given style.

Rules:
- Keep every constraint and every time window of the original with the same meaning (e.g. "the last third of the
  trajectory" stays the last third; "whenever within 20 m" stays a rule that holds whenever inside that range).
- Use exactly the new numbers listed, written with digits, in the units listed (or the unit spelled out in words).
  Numbers of the original that are not listed stay as in the original. Add no other numbers.
- Keep the same goal (where the trajectory ends). Add no constraint, drop none.
- Approximation words of the original (about, roughly, or so) stay; add none where the original has none.
- One to three sentences of plain English. Do not copy sentences of the original. Do not start with "Create a new
  scenario" or with "Dock with the target".

Items:
{items}

Answer with JSON only: {{"<id>": "<request text>", ...}}"""


def item_text(v):
    if v["wording_only"]:
        change = "no number changes: repeat every number and approximation of the original exactly"
    else:
        change = "; ".join(f"{w}: {x:g} {u}" for w, x, u in v["stated"])
    return f'- id: {v["id"]}\n  style: {v["style"]}\n  original: "{v["base_prompt"]}"\n  new values: {change}'


def ask(prompt):
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("claude") or "claude"
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([exe, "-p", prompt, "--model", WRITER_MODEL, "--tools", "", "--strict-mcp-config",
                            "--setting-sources", "", "--output-format", "json"],
                           capture_output=True, text=True, encoding="utf-8", cwd=tmp, timeout=900)
    out = json.loads(r.stdout)
    body = out.get("result", "")
    try:
        return json.JSONDecoder().raw_decode(body[body.find("{"):])[0], out.get("usage")
    except ValueError:
        pass
    # One malformed entry must not lose the others: decode the value after each '"<id>":' separately.
    got, dec = {}, json.JSONDecoder()
    for m in re.finditer(r'"([A-Za-z]\d\d-v\d\d|base-[A-Za-z]\d\d)"\s*:\s*', body):
        try:
            got[m.group(1)] = dec.raw_decode(body[m.end():])[0]
        except ValueError:
            continue
    return got, out.get("usage")


def write_texts(folder, todo, texts, log_name):
    groups = {}
    for v in todo:
        groups.setdefault(v["base"], []).append(v)
    usage = []
    for bid, group in groups.items():
        got, u = ask(WRITER.format(items="\n".join(item_text(v) for v in group)))
        usage.append(u)
        for v in group:
            if isinstance(got.get(v["id"]), str):
                texts[v["id"]] = got[v["id"]].strip()
        V.write(folder / "texts.json", texts)
        print(f"{bid}: {sum(v['id'] in got for v in group)} of {len(group)} written", flush=True)
    V.write(folder / log_name, usage)


def cmd_write(a):
    folder = Path(a.folder)
    specs = V.load(folder / "specs.json")
    path = folder / "texts.json"
    texts = V.load(path) if path.exists() else {}
    todo, per_base = [], {}
    for v in sorted(specs["variants"], key=lambda v: (v["base"], int(v["id"].split("-v")[1]))):
        if solver_ok(v):
            per_base[v["base"]] = per_base.get(v["base"], 0) + 1
            if per_base[v["base"]] <= a.limit and v["id"] not in texts:
                todo.append(v)  # texts only for the first --limit solver-valid variants of each request
    write_texts(folder, todo, texts, "writer_usage.json")


# ---------------------------------------------------------------- checks
READER_BATCH = """You read spacecraft rendezvous requests and list exactly what each one asks for. Do not plan anything.

{catalogue}

Requests:
{items}

Answer with JSON only, one entry per request id:
{{"<id>": {{"goal": "<goal>", "constraints": [{{"kind": "<kind>", "values": {{"<name>": <number or string>}}, "unit": "<units as written>", "approximate": <true if the text says about/roughly/or so>}}]}}, ...}}"""


def read_batch(folder, items):
    """Blind readings of [(id, text)], cached by text and instructions in readings.json."""
    path = folder / "readings.json"
    cache = V.load(path) if path.exists() else {}
    tag = V.hashlib.sha1((READER_BATCH + V.CATALOGUE).encode()).hexdigest()[:8]
    need = [(i, t) for i, t in items if f"{tag} {t}" not in cache]
    for start in range(0, len(need), 10):
        chunk = need[start:start + 10]
        body = "\n".join(f'- {i}: "{t}"' for i, t in chunk)
        got, u = ask(READER_BATCH.format(catalogue=V.CATALOGUE, items=body))
        for i, t in chunk:
            if isinstance(got.get(i), dict):
                cache[f"{tag} {t}"] = {"reading": got[i], "usage_batch": u}
        V.write(path, cache)
        print(f"read {min(start + 10, len(need))} of {len(need)}", flush=True)
    return {i: (cache.get(f"{tag} {t}") or {}).get("reading") for i, t in items}


def all_numbers(obj):
    return [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", json.dumps(obj))]


def compare_to_base(read, base_read):
    """Wording-only variants: the blind reading must equal the blind reading of the base request (same goal, same
    constraint kinds). Tier-3 wording is translated into reference constraints by hand, so the
    reader's kinds are compared with its own reading of the original, not with the mapping."""
    if not isinstance(read, dict) or not isinstance(base_read, dict):
        return ["no reading"]
    problems = []
    if read.get("goal") != base_read.get("goal"):
        problems.append(f"goal {read.get('goal')} != consensus {base_read.get('goal')}")
    kinds = lambda r: sorted({c.get("kind") for c in r.get("constraints") or []})
    if kinds(read) != kinds(base_read):
        problems.append(f"kinds {kinds(read)} != consensus {kinds(base_read)}")
    return problems  # numbers: every number of the base text must be in the variant (text check)


def compare(v, read, base_read=None):
    if v["wording_only"]:
        return compare_to_base(read, base_read)
    base_read = base_read if base_read and int(base_read.get("support", "0 of 1").split()[0]) >= 3 else None
    if not isinstance(read, dict):
        return ["no reading"]
    problems = []
    names_goal = re.search(r"dock|ahead|behind|starting position|return", v.get("base_prompt", ""), re.I)
    if read.get("goal") != v["goal"] and not (read.get("goal") is None and not names_goal):
        problems.append(f"goal {read.get('goal')} != {v['goal']}")
    want = sorted({kind_name(c) for c in v["constraints"]})
    if base_read and base_read.get("constraints") is not None:  # consensus reading of the request's variants
        # required: kinds in both the mapping and the consensus reading (the reader's labels for unnamed constraints vary)
        cons_kinds = {c.get("kind") for c in base_read["constraints"]}
        want = sorted(cons_kinds & set(want)) or sorted(cons_kinds)
        if read.get("goal") in (base_read.get("goal"), v["goal"]):
            problems = [p for p in problems if not p.startswith("goal")]  # same goal as the request's consensus
    got = read.get("constraints") or []
    got_kinds = sorted({c.get("kind") for c in got})
    missing, extra = [k for k in want if k not in got_kinds], [k for k in got_kinds if k not in want]
    if v["base"] == "P32" and set(got_kinds) & {"keep_in", "keep_out"}:
        missing, extra = [], [k for k in extra if k not in ("keep_in", "keep_out")]
    # "within X m of the target at one instant" (keep-in at a single node) is a waypoint at the target: same meaning.
    if any(c["type"] == "T02" and "at" in c["params"] for c in v["constraints"]) and "waypoint" in got_kinds:
        missing, extra = [k for k in missing if k != "keep_in"], [k for k in extra if k != "waypoint"]
    extra = [k for k in extra if k != "other" and not (base_read and k in {c.get("kind") for c in base_read["constraints"]})]
    if len(missing) == 1 and "other" in got_kinds:
        missing = []  # one constraint the reader could not name, read as "other"
    if missing:
        problems.append(f"missing kinds {missing}")
    if extra:
        problems.append(f"extra kinds {extra}")
    if not v["wording_only"]:
        nums = all_numbers(got)
        for what, x, unit in v["stated"]:
            cands = [x, x / 100] if unit == "%" else [x]
            if any(w in what for w in ("offset limit", "half-width", "lateral offset")):
                cands.append(2 * x)
            if "corridor width" in what:
                cands.append(x / 2)
            if unit == "%":
                cands += [100 - x, (100 - x) / 100]
            if not any(abs(n - c) <= 0.02 * max(abs(c), 1e-9) for n in nums for c in cands):
                si = V.si(x, unit)
                if si is None or not any(V.si(n, u) is not None and abs(V.si(n, u) - si) <= 0.02 * si
                                         for n in nums for u in ("mm/s", "cm/min", "m/s", "m", "min", "s")):
                    problems.append(f"{what} {x:g} {unit} not read")
    return problems


def cmd_check(a):
    folder = Path(a.folder)
    specs = V.load(folder / "specs.json")
    texts = V.load(folder / "texts.json")
    held = {k: V.grams(t) for k, t in V.held_out_texts().items()}
    variants = [v for v in specs["variants"] if v["id"] in texts and solver_ok(v)]
    bases = sorted({(f"base-{v['base']}", v["base_prompt"]) for v in variants if v["wording_only"]})
    readings = read_batch(folder, [(v["id"], texts[v["id"]]) for v in variants] + bases)
    # Wording-only variants: reference reading = the most common (goal, kinds) among the readings of the base request
    # and of its variants (one reading alone is noisy; a variant read differently from the consensus fails).
    consensus = {}
    for bid in {v["base"] for v in variants}:
        rs = [readings.get(f"base-{bid}")] + [readings.get(v["id"]) for v in variants if v["base"] == bid]
        keys = [(r.get("goal"), tuple(sorted({c.get("kind") for c in r.get("constraints") or []})))
                for r in rs if isinstance(r, dict)]
        if keys:
            goal, kinds = max(set(keys), key=keys.count)
            consensus[bid] = {"goal": goal, "constraints": [{"kind": k} for k in kinds],
                              "support": f"{keys.count((goal, kinds))} of {len(keys)}"}
    V.write(folder / "consensus.json", consensus)
    report = []
    for v in variants:
        text = texts[v["id"]]
        nums = V.numbers(text)
        missing = [x for _, x, _ in v["stated"] if not any(abs(float(x) - y) < 1e-6 for y in nums)]
        g = V.grams(text)
        ov, closest = max(((len(g & h) / max(len(g), 1), k) for k, h in held.items()), default=(0, None))
        problems = compare(v, readings.get(v["id"]), consensus.get(v["base"]))
        report.append({"id": v["id"], "base": v["base"], "text": text, "missing_numbers": missing,
                       "overlap": round(ov, 2), "closest_held_out": closest, "reader_problems": problems,
                       "pass": not missing and ov <= 0.3 and not problems})
    V.write(folder / "report.json", report)
    failed_solver = [v["id"] for v in specs["variants"] if not solver_ok(v)]
    passed = [r for r in report if r["pass"]]
    md = ["# Variant pool checks", "",
          f"- variants drawn: {len(specs['variants'])}; failed the solver: {len(failed_solver)}",
          f"- texts checked: {len(report)}; pass every check: {len(passed)}", "",
          "| id | numbers | overlap (closest held-out) | blind reading | text |", "|---|---|---|---|---|"]
    md += [f"| {r['id']} | {'ok' if not r['missing_numbers'] else r['missing_numbers']} | {r['overlap']} "
           f"({r['closest_held_out']}) | {'; '.join(r['reader_problems']) or 'ok'} | {r['text']} |"
           for r in report if not r["pass"]]
    md += ["", "Passing variants: `pool.json` after `export`. Failed the solver: " + ", ".join(failed_solver)]
    (folder / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(passed)} of {len(report)} texts pass; {len(failed_solver)} variants failed the solver")


def cmd_rewrite(a):
    folder = Path(a.folder)
    specs = V.load(folder / "specs.json")
    texts = V.load(folder / "texts.json")
    report = {r["id"]: r for r in V.load(folder / "report.json")}
    todo = []
    for v in specs["variants"]:
        r = report.get(v["id"])
        if r and not r["pass"] and not v.get("rewritten"):
            v["rewritten"] = True
            v["style"] = STYLES[(STYLES.index(v["style"]) + 3) % len(STYLES)]
            todo.append(v)
            texts.pop(v["id"], None)
    V.write(folder / "specs.json", specs)
    write_texts(folder, todo, texts, "writer_usage_rewrite.json")
    print(f"{len(todo)} texts rewritten; run check again")


def cmd_export(a):
    folder = Path(a.folder)
    specs = {v["id"]: v for v in V.load(folder / "specs.json")["variants"]}
    report, per_base = [], {}
    for r in sorted((r for r in V.load(folder / "report.json") if r["pass"]),
                    key=lambda r: (r["base"], int(r["id"].split("-v")[1]))):
        if per_base.get(r["base"], 0) < a.keep:  # the first --keep passing candidates of each request
            per_base[r["base"]] = per_base.get(r["base"], 0) + 1
            report.append(r)
    V.write(folder / "pool.json", [{"id": r["id"], "prompt": r["text"]} for r in report])
    V.write(folder / "pool_mapping.json", {
        "_doc": "Reference constraints of the passing variants (build.py export; do not edit).",
        "prompts": [{"id": r["id"], "types": specs[r["id"]]["types"], "goal": specs[r["id"]]["goal"],
                     "source": specs[r["id"]]["base"], "prompt": r["text"],
                     "constraints": specs[r["id"]]["constraints"]} for r in report]})
    per = {}
    for r in report:
        per[r["base"]] = per.get(r["base"], 0) + 1
    print(f"{len(report)} variants exported; per base request: min {min(per.values())}, max {max(per.values())}, "
          f"bases with none: {sorted(set(v['base'] for v in specs.values()) - set(per))}")


def main():
    import sys as _s
    if len(_s.argv) > 2:
        POOL_FEAS["folder"] = Path(_s.argv[2]) / "feasibility"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("extend")
    p.add_argument("folder")
    p.add_argument("--candidates", type=int, default=13)
    p.add_argument("--short-target", type=int, default=0)
    p.add_argument("--keep", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    for name in ("feasibility", "write", "check", "rewrite", "export"):
        p = sub.add_parser(name)
        p.add_argument("folder")
        if name == "feasibility":
            p.add_argument("--jobs", type=int, default=3)
        if name == "write":
            p.add_argument("--limit", type=int, default=12)
        if name == "export":
            p.add_argument("--keep", type=int, default=10)
    a = ap.parse_args()
    {"sample": cmd_sample, "extend": cmd_extend, "feasibility": cmd_feasibility, "write": cmd_write, "check": cmd_check,
     "rewrite": cmd_rewrite, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
