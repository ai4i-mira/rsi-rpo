"""Variants of the training requests: same constraint types, new values, new wording, each one verified.

  python rsi/request_variants/variants.py sample P16 G11 ... --n 10 --seed 0 --out rsi/request_variants/pilot
  python rsi/request_variants/variants.py feasibility rsi/request_variants/pilot
  (write the texts into <out>/texts.json: {"<variant id>": "<request text>"})
  python rsi/request_variants/variants.py check rsi/request_variants/pilot

sample       draws new values for each base request (rules in SAMPLERS: within the range the pool already uses for
             that constraint kind, never the base value, never a validation or test request's constraints) and
             writes specs.json: the reference constraints (the judge's mapping) plus `stated`, the values the text
             must say, and the wording style of each variant.
feasibility  writes mapping.json and solves every variant with the reference solver (check_feasibility.py):
             feasible, every constraint binding, not parked. A state-triggered rule whose reference switch fails is
             retried with the other switch values the pool uses (the judge never reads that parameter).
check        per variant: every stated number appears in the text; word 4-gram overlap with each validation and
             test request; a blind reading by a second model (claude -p, Sonnet, no tools, sees only the text and a
             catalogue of constraint kinds) compared with `stated`. Writes report.json and report.md.
"""
import argparse
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTING = HERE.parent
REPO = TESTING.parent
SPLIT = TESTING / "prompts" / "split_v2"
CHECK = TESTING / "feasibility" / "check_feasibility.py"
NODE_MIN = 27522.0 / 74 / 60  # minutes between nodes: 5-orbit horizon, 75 nodes
READER_MODEL = "claude-sonnet-5-5"

# The wording styles, one per variant (cycled). Text is written from the spec, in this style.
STYLES = [
    "terse command",
    "hardware or operations reason first, then the limit",
    "short mission context",
    "limit stated first, goal last",
    "polite request",
    "requirements list in one sentence",
    "ground-controller voice",
    "phrased as a ceiling or prohibition (never, no more than)",
    "different units from the base request",
    "engineering specification",
]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def mapping():
    return {p["id"]: p for p in load(SPLIT / "mapping.json")["prompts"]}


def held_out_constraints():
    """(goal, constraints) of every validation and test request, without reference-only parameters."""
    m = mapping()
    ids = [p["id"] for s in ("validation", "test_improvement", "test_retention") for p in load(SPLIT / f"{s}.json")]
    return {(m[i]["goal"], canon(m[i]["constraints"])) for i in ids}


def canon(constraints):
    drop = {"reference_switch", "reference_window", "total_ref", "reference_side"}
    return json.dumps(sorted(json.dumps({"type": c["type"], **{k: v for k, v in c["params"].items() if k not in drop}},
                                        sort_keys=True) for c in constraints))


# ---------------------------------------------------------------- samplers: base request -> (constraints, stated)
# Each returns the judge's constraints and `stated`: the values the text must contain, in the units it uses.
# Ranges are those the pool already uses for the constraint kind (rsi/feasibility mappings).
def s_P16(base, rng):
    v = rng.choice([1, 1.5, 2, 2.5, 3, 3.5, 4.5, 5, 5.5, 6])  # mm/s; base 4
    return ([{"type": "T06", "params": {"v_max": v / 1000, "window": [0.7, 1]}}],
            {"speed_limit_mm_s": v, "window": "last 30% of the trajectory"})


def s_P37(base, rng):
    hw = rng.choice([1, 1.25, 1.5])  # corridor half-width, m (2-3 m wide); base 1
    v = rng.choice([1, 1.5, 2, 2.5, 3.5, 4, 5, 6])  # mm/s; base 3
    return ([{"type": "T04", "params": {"form": "corridor", "axes": ["R", "N"], "half_width": hw}},
             {"type": "T06", "params": {"v_max": v / 1000, "window": [0.6667, 1]}}],
            {"corridor_width_m": 2 * hw, "speed_limit_mm_s": v, "window": "last third of the trajectory"})


def s_G11(base, rng):
    v = rng.choice([6, 9, 10, 12, 18, 20, 24])  # cm/min (1-4 mm/s); base 15
    r = rng.choice([6, 8, 10, 12, 15, 18, 22, 25])  # m; base 20
    return ([{"type": "T10", "params": {"kind": "speed_when_inside", "v_max": round(v / 6000, 6), "trigger_range": r,
                                        "reference_switch": 0.7}}],
            {"speed_limit_cm_min": v, "trigger_range_m": r})


def s_C20(base, rng):
    x = rng.choice([25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90])  # "about x minutes"; band +-25%; base 20
    low = 0.75 * x
    return ([{"type": "T10", "params": {"kind": "burn_spacing", "min_gap": math.ceil(low / NODE_MIN - 1e-9)}}],
            {"approx_gap_min": x, "approx_band_min": [low, 1.25 * x]})


def s_wording_only(base, rng):
    return base["constraints"], {"note": "wording only: the base request leaves a placement open (review)"}


SAMPLERS = {"P16": s_P16, "P37": s_P37, "G11": s_G11, "C20": s_C20, "C11": s_wording_only}
SWITCHES = [0.7, 0.75, 0.8, 0.68, 0.63, 0.78, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2]  # reference_switch values to try (reference only; the judge never reads it)


def cmd_sample(a):
    m, held = mapping(), held_out_constraints()
    rng = random.Random(a.seed)
    specs = []
    for bid in a.ids:
        base, seen = m[bid], set()
        for k in range(a.n):
            for _ in range(200):
                cons, stated = SAMPLERS[bid](base, rng)
                key = canon(cons) + json.dumps(stated, sort_keys=True)
                if SAMPLERS[bid] is not s_wording_only and (key in seen or (base["goal"], canon(cons)) in held):
                    continue
                if SAMPLERS[bid] is not s_wording_only:
                    seen.add(key)
                break
            else:
                raise SystemExit(f"{bid}: could not draw {a.n} distinct variants")
            specs.append({"id": f"{bid}-v{k + 1:02d}", "base": bid, "goal": base["goal"], "types": base["types"],
                          "constraints": cons, "stated": stated, "style": STYLES[k % len(STYLES)],
                          "base_prompt": base["prompt"]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "specs.json", {"seed": a.seed, "variants": specs})
    print(f"{len(specs)} variants -> {out / 'specs.json'}")


# ---------------------------------------------------------------- feasibility
def run_check(ids, mp, out, jobs):
    subprocess.run([sys.executable, str(CHECK), *ids, "--mapping", str(mp), "--out", str(out), "--jobs", str(jobs)],
                   check=True, stdout=subprocess.DEVNULL)


def verdict(out, vid):
    f = out / f"{vid}.json"
    return load(f)["verdict"] if f.exists() else None


def ok(v):
    return bool(v) and v["feasible"] and v["all_bind"] and v["all_needed"] in (None, True) and not v["parked"]


def cmd_feasibility(a):
    folder = Path(a.folder)
    specs = load(folder / "specs.json")
    variants = specs["variants"]
    out = folder / "feasibility"
    mp = folder / "mapping.json"

    def dump():
        write(mp, {"_doc": "Reference constraints of the variants (generated by variants.py; do not edit).",
                   "prompts": [{"id": v["id"], "types": v["types"], "goal": v["goal"], "source": v["base"],
                                "prompt": v.get("text", ""), "constraints": v["constraints"]} for v in variants]})

    todo = [v for v in variants if SAMPLERS[v["base"]] is not s_wording_only]
    for v in variants:
        if v not in todo:
            v["feasibility"] = "base request (wording only)"
    for attempt, sw in enumerate([None] + SWITCHES[1:]):
        if not todo:
            break
        for v in todo:
            if sw is not None:
                for c in v["constraints"]:
                    if "reference_switch" in c["params"]:
                        c["params"]["reference_switch"] = sw
        dump()
        run_check([v["id"] for v in todo], mp, out, a.jobs)
        left = []
        for v in todo:
            ver = verdict(out, v["id"])
            v["feasibility"] = ver
            switchable = any("reference_switch" in c["params"] for c in v["constraints"])
            if not ok(ver) and switchable:
                left.append(v)
        print(f"attempt {attempt + 1}: {len(todo) - len(left)} of {len(todo)} settled")
        todo = left
    dump()
    write(folder / "specs.json", specs)
    good = sum(isinstance(v["feasibility"], str) or ok(v["feasibility"]) for v in variants)
    print(f"{good} of {len(variants)} variants pass the solver checks")


# ---------------------------------------------------------------- text checks
CATALOGUE = """Constraint kinds (pick the ones the request asks for; a request may combine several):
- keep_out: stay outside a sphere or ellipsoid around the target. values: radius_m or semi_axes_m
- keep_in: stay within a distance of the target during a time window. values: radius_m
- waypoint: pass through a point. values: point_m, tolerance_m
- halfspace_or_corridor: stay on one side of a plane, or inside a corridor around an axis. values: offset_m or corridor_width_m (full width)
- approach_cone: arrive inside a cone. values: half_angle_deg, axis
- speed_limit_window: relative speed below a limit during a time window. values: speed_limit (with unit), window (in words)
- thrust_cap: limit on each burn. values: cap (with unit)
- delta_v_budget: total delta-v limit in a window. values: budget (with unit)
- coast: no burns in a window. values: window
- speed_limit_when_close: relative speed below a limit whenever the chaser is within a range of the target. values: speed_limit (with unit), trigger_range_m
- cone_when_close, corridor_when_close: geometric rule active within a range. values: as above plus trigger_range_m
- always_closing, avg_closing: range never increases / average closing rate. values: trigger_range_m, rate
- burn_spacing: minimum time between consecutive burns. values: gap (with unit), approximate (true/false)
- dwell: stay continuously within a distance for a duration. values: radius_m, duration (with unit)
- relative_budget, out_of_plane, plume, other: describe in words
Goals (where the trajectory ends): dock (docked with the target), pass_by (100 m ahead of the target),
reach_50_ahead (50 m ahead), end_30_ahead (30 m ahead), end_10_behind (10 m behind), return_start (back at the start, 100 m behind)."""

READER = """You read a spacecraft rendezvous request and list exactly what it asks for. Do not plan anything.

{catalogue}

Request:
\"\"\"{text}\"\"\"

Answer with JSON only, no prose:
{{"goal": "<goal>", "constraints": [{{"kind": "<kind>", "values": {{"<name>": <number or string>}}, "unit": "<units as written>", "approximate": <true if the text says about/roughly/or so>}}]}}"""


def blind_read(text):
    exe = shutil.which("claude") or "claude"
    with tempfile.TemporaryDirectory() as tmp:  # empty folder: no project instructions are loaded
        r = subprocess.run([exe, "-p", READER.format(catalogue=CATALOGUE, text=text), "--model", READER_MODEL,
                            "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--output-format", "json"],
                           capture_output=True, text=True, encoding="utf-8", cwd=tmp, timeout=600)
    out = json.loads(r.stdout)
    body = out.get("result", "")
    start = body.find("{")
    try:
        return json.JSONDecoder().raw_decode(body[start:])[0], out.get("usage")  # first JSON object, text after ignored
    except ValueError:
        return {"error": body[:300]}, out.get("usage")


def cached_read(folder, text):
    """Blind reading of a text, reused from <folder>/readings.json when the same text was read before."""
    path = folder / "readings.json"
    cache = load(path) if path.exists() else {}
    key = f"{hashlib.sha1((READER + CATALOGUE + READER_MODEL).encode()).hexdigest()[:8]} {text}"  # new instructions: read again
    if key not in cache:
        read, usage = blind_read(text)
        cache[key] = {"reading": read, "usage": usage}
        write(path, cache)
    return cache[key]["reading"], cache[key]["usage"]


def numbers(text):
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?", text)]


def grams(text, n=4):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def held_out_texts():
    return {p["id"]: p["prompt"] for s in ("validation", "test_improvement", "test_retention") for p in load(SPLIT / f"{s}.json")}


def stated_numbers(stated):
    vals = []
    for k, v in stated.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals.append(float(v))
    return vals


# What the blind reading must find, per base request: (kind, quantity, stated key or fixed value). Quantities are
# compared after unit conversion, within 2%; `approx` requires the reader to mark the constraint approximate.
EXPECT = {
    "P16": [("speed_limit_window", "speed", "speed_limit_mm_s", "mm/s")],
    "P37": [("halfspace_or_corridor", "width", "corridor_width_m", "m"),
            ("speed_limit_window", "speed", "speed_limit_mm_s", "mm/s")],
    "G11": [("speed_limit_when_close", "speed", "speed_limit_cm_min", "cm/min"),
            ("speed_limit_when_close", "range", "trigger_range_m", "m")],
    "C20": [("burn_spacing", "time", "approx_gap_min", "min", "approx")],
    "C11": [("dwell", "range", 10, "m", "approx"), ("dwell", "time", 91.7, "min", "approx")],
}
TO_SI = {"mm/s": 1e-3, "millimetres per second": 1e-3, "millimeters per second": 1e-3, "cm/s": 1e-2,
         "cm/min": 1e-2 / 60, "centimetres per minute": 1e-2 / 60, "centimeters per minute": 1e-2 / 60, "m/s": 1,
         "m": 1, "metres": 1, "meters": 1, "min": 60, "minutes": 60, "minute": 60, "h": 3600, "hour": 3600,
         "hours": 3600, "orbit": 91.7 * 60, "orbits": 91.7 * 60, "s": 1}
QUANTITY_KEYS = {"speed": ("speed", "velocity", "rate"), "range": ("range", "radius", "distance"),
                 "width": ("width",), "time": ("gap", "duration", "interval", "time", "cooldown")}


def si(value, unit):
    u = (unit or "").strip().lower()
    for name in sorted(TO_SI, key=len, reverse=True):
        if u.endswith(name) or u == name:
            return float(value) * TO_SI[name]
    return None


def unit_for(quantity, key, declared):
    """The unit of one read value: from the key's suffix (radius_m), else the declared unit that fits the quantity."""
    k = key.lower()
    for suffix, unit in (("_mm_s", "mm/s"), ("_cm_min", "cm/min"), ("_m_s", "m/s"), ("_m", "m"), ("_min", "min"),
                         ("_s", "s"), ("_orbits", "orbits"), ("_orbit", "orbit")):
        if k.endswith(suffix):
            return unit
    parts = [p.strip() for p in re.split(r",|;| and ", declared or "") if p.strip()]
    fits = {"speed": lambda p: "/" in p or " per " in p,
            "range": lambda p: "/" not in p and " per " not in p and p.rstrip("s").endswith(("m", "metre", "meter")),
            "width": lambda p: "/" not in p and " per " not in p and p.rstrip("s").endswith(("m", "metre", "meter")),
            "time": lambda p: any(w in p for w in ("min", "hour", "orbit")) or p == "s"}[quantity]
    return next((p for p in parts if fits(p)), parts[0] if parts else "")


def reader_values(c, quantity):
    """(value, unit) pairs of a read constraint for one quantity; a value may be '9 cm/min' or 9 with `unit`."""
    out = []
    for k, v in (c.get("values") or {}).items():
        if not any(s in k.lower() for s in QUANTITY_KEYS[quantity]):
            continue
        if isinstance(v, str):
            s = re.sub(r"^\s*(about|roughly|approximately|approx\.?|~|≈)\s*", "", v.lower())
            s = re.sub(r"^(a|one|an)\b", "1", s)
            s = re.sub(r"^(half an?|half)\b", "0.5", s)
            s = re.sub(r"^(full|complete)\s+", "1 ", s)
            m = re.match(r"\s*([\d.]+)\s*(?:full\s+|complete\s+)?(.*)", s)
            if m:
                out.append((float(m.group(1)), m.group(2) or unit_for(quantity, k, c.get("unit"))))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((v, unit_for(quantity, k, c.get("unit"))))
    return out


def compare(v, read):
    """Problems found by comparing the blind reading with the spec (empty list = agreement)."""
    if not read or "error" in read:
        return ["no reading"]
    problems = []
    if read.get("goal") != v["goal"]:
        problems.append(f"goal {read.get('goal')} != {v['goal']}")
    rows = EXPECT[v["base"]]
    kinds = {r[0] for r in rows}
    got = read.get("constraints") or []
    extra = [c.get("kind") for c in got if c.get("kind") not in kinds]
    if extra:
        problems.append(f"extra constraints {extra}")
    for row in rows:
        kind, quantity, key, unit = row[:4]
        want = (v["stated"][key] if isinstance(key, str) else key)
        want_si = si(want, unit)
        cands = [c for c in got if c.get("kind") == kind]
        if not cands:
            problems.append(f"missing {kind}")
            continue
        vals = [si(x, u) for c in cands for x, u in reader_values(c, quantity)]
        if not any(x is not None and abs(x - want_si) <= 0.02 * want_si for x in vals):
            tol = 0.3 if len(row) > 4 else 0.02  # approximate values: the reading may round "about one orbit"
            if not any(x is not None and abs(x - want_si) <= tol * want_si for x in vals):
                problems.append(f"{kind} {quantity}: read {vals}, expected {want} {unit}")
        if len(row) > 4 and not any(c.get("approximate") for c in cands):
            problems.append(f"{kind} not read as approximate")
    return problems


def cmd_check(a):
    folder = Path(a.folder)
    specs = load(folder / "specs.json")
    texts = load(folder / "texts.json")
    held = {k: grams(v) for k, v in held_out_texts().items()}
    report = []
    for v in specs["variants"]:
        text = texts.get(v["id"])
        if not text:
            continue
        v["text"] = text
        nums = numbers(text)
        missing = [x for x in stated_numbers(v["stated"]) if not any(abs(x - y) < 1e-9 for y in nums)]
        g = grams(text)
        overlap = max(((len(g & h) / max(len(g), 1), k) for k, h in held.items()), default=(0, None))
        read, usage = (None, None) if a.no_reader else cached_read(folder, text)
        problems = [] if a.no_reader else compare(v, read)
        fz = v.get("feasibility")
        solver = "base" if isinstance(fz, str) else ("ok" if ok(fz) else "FAIL " + ", ".join(k for k in ("feasible", "all_bind") if not (fz or {}).get(k)) + (" not-needed" if fz and fz.get("all_needed") is False else "") + (" parked" if fz and fz.get("parked") else ""))
        report.append({"id": v["id"], "base": v["base"], "style": v["style"], "text": text, "stated": v["stated"],
                       "constraints": v["constraints"], "solver": solver, "missing_numbers": missing,
                       "max_overlap": round(overlap[0], 2), "closest_held_out": overlap[1], "reader": read,
                       "reader_problems": problems, "reader_usage": usage})
        print(f"{v['id']}: solver {solver}, missing {missing or '-'}, overlap {overlap[0]:.2f} ({overlap[1]}), "
              f"reader {problems or 'ok'}", flush=True)
    write(folder / "report.json", report)
    write(folder / "specs.json", specs)
    md = ["# Variant checks", "", "| id | solver | numbers | overlap (closest held-out) | blind reading | text |",
          "|---|---|---|---|---|---|"]
    for r in report:
        md.append(f"| {r['id']} | {r['solver']} | {'ok' if not r['missing_numbers'] else r['missing_numbers']} | "
                  f"{r['max_overlap']} ({r['closest_held_out']}) | {'; '.join(r['reader_problems']) or 'ok'} | "
                  f"{r['text']} |")
    passed = [r for r in report if r["solver"] in ("ok", "base") and not r["missing_numbers"]
              and r["max_overlap"] <= 0.3 and not r["reader_problems"]]
    md += ["", f"{len(passed)} of {len(report)} variants pass every check (overlap threshold 0.3)."]
    (folder / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(md[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("ids", nargs="+")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("feasibility")
    p.add_argument("folder")
    p.add_argument("--jobs", type=int, default=3)
    p = sub.add_parser("check")
    p.add_argument("folder")
    p.add_argument("--no-reader", action="store_true")
    a = ap.parse_args()
    {"sample": cmd_sample, "feasibility": cmd_feasibility, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
