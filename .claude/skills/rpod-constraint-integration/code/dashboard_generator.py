"""Dashboard generation for RPOD scenarios with separated output folders."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import hashlib
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST: dict[str, Any] = {
    "families": [
        {
            "family_id": "ungrouped",
            "label": "Ungrouped",
            "description": "Scenarios not listed in scenario_manifest.json",
            "scenarios": [],
            "parameter_sets": [],
        }
    ]
}


# One MathJax config for every page. $...$ / $$...$$ are the delimiters; \( \) and \[ \] are
# escaped once more for the JS string so a plain '(' or '[' is never treated as math.
MATHJAX = (
    "<script>MathJax={tex:{inlineMath:[['$','$'],['\\\\(','\\\\)']],"
    "displayMath:[['$$','$$'],['\\\\[','\\\\]']]},"
    "options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']}}</script>"
    "<script src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js' async></script>"
)


def _norm_status(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    s = str(value).strip().upper()
    if s in {"PASS", "TRUE", "OPTIMAL"}:
        return "PASS"
    if s in {"FAIL", "FALSE", "INFEASIBLE"}:
        return "FAIL"
    # MAX_W = maximum penalty weight, expected termination for soft non-convex constraints.
    # MAX_ITER = SCP iteration limit reached. Both are solver-level warnings, not failures;
    # validation status determines whether the solution is usable.
    if s in {"WARN", "WARNING", "MAX_W", "MAX_ITER", "CONVERGED_STAGNATION"} or s.startswith("STOPPED_"):
        return "WARN"
    return s


def _status_class(value: str) -> str:
    v = _norm_status(value)
    if v == "PASS":
        return "ok"
    if v in {"FAIL", "ERROR", "NO_CHECKS"}:
        return "bad"
    if v == "UNKNOWN":
        return "muted"
    return "warn"


def _slug(name: str) -> str:
    out = []
    for ch in str(name).lower():
        if ch.isalnum() or ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("-")
    return "".join(out)


def _dashboard_key(rel_case_path: str, root: Path, safe_total: int = 255) -> str:
    """Return a filesystem-safe dashboard folder key with length protection.

    Windows MAX_PATH is 260 chars, so `<root>/dashboards/scenarios/<key>/dashboard.html`
    must fit under that. The budget is derived from the actual root path length
    (root depth varies a lot across installs/worktrees) rather than a fixed constant.
    No artificial floor: on very deep roots the budget can shrink to nothing, in
    which case we fall back to the bare 10-char digest rather than guaranteeing a
    minimum key length that could push the full path back past 260.
    """
    base = _slug(rel_case_path)
    fixed = root / "dashboards" / "scenarios" / "x" / "dashboard.html"
    overhead = len(str(fixed)) - 1  # subtract the 1-char "x" placeholder
    max_len = safe_total - overhead
    digest = hashlib.sha1(str(rel_case_path).encode("utf-8")).hexdigest()[:10]
    if len(base) <= max_len:
        return base

    head = base[: max_len - 11].rstrip("-_") if max_len > 11 else ""
    if not head:
        return digest
    return f"{head}-{digest}"


def _fmt_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if value is None:
        return "-"
    return str(value)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return default


def _extract_display_params(case_params: dict[str, Any], case_name: str) -> str:
    """Extract key parameters and format as a display name."""
    if not isinstance(case_params, dict):
        return case_name
    
    # Key parameters to display (in order)
    key_params = [
        ("cone_half_angle_deg", "cone", "°"),
        ("cone_direction", "dir", ""),
        ("final_approach_radius_m", "r", "m"),
        ("final_velocity_threshold_mms", "v", "mm/s"),
        ("final_window_pct", "win", "%"),
    ]
    
    parts = []
    for param_key, display_name, unit in key_params:
        value = case_params.get(param_key)
        if value is not None:
            if isinstance(value, float):
                formatted = f"{value:.6g}"
            else:
                formatted = str(value)
            parts.append(f"{display_name}={formatted}{unit}")
    
    return ", ".join(parts) if parts else case_name


def _extract_solve_validation_detail(report: dict[str, Any]) -> tuple[str, str]:
    """Extract solve and validation details for display.
    
    Returns (solve_detail, validation_detail) where each is HTML formatted.
    """
    solve_detail = ""
    solve_status = report.get("solve_status", "UNKNOWN")
    if solve_status:
        solve_detail = f"<strong>Solve:</strong> {escape(str(solve_status).upper())}"
        solver_msg = report.get("solver_message", "")
        if solver_msg:
            solve_detail += f" - {escape(str(solver_msg))}"
    
    validation_detail = ""
    validation = report.get("validation", {})
    if isinstance(validation, dict) and validation:
        checks = [(k, v) for k, v in validation.items() if k not in {"all_pass", "status"}]
        if checks:
            check_rows = []
            for check_name, check_value in sorted(checks):
                status = "✓ PASS" if check_value else "✗ FAIL"
                check_rows.append(f"<div style='margin:4px 0'><code>{escape(check_name)}</code>: {status}</div>")
            if check_rows:
                validation_detail = f"<strong>Validation Checks:</strong><div style='margin-left:12px'>{''.join(check_rows)}</div>"
    
    return solve_detail, validation_detail


def _checks_table(report: dict[str, Any]) -> str:
    """Per-check table (value vs limit at the worst time step) from run_scenario.py reports."""
    checks = report.get("checks") if isinstance(report, dict) else None
    if not isinstance(checks, list) or not checks:
        return ""

    def num(v):
        return "-" if v is None else _fmt_value(v)

    rows = []
    # Failing checks first (they are what a reader opens the page for), then informational ones
    # outside their limit, which are reported but do not decide PASS/FAIL.
    def rank(c):
        return 2 if c.get("passed") else (1 if c.get("informational") else 0)

    for c in sorted(checks, key=rank):
        status = _status_pill("PASS" if c.get("passed") else ("INFO" if c.get("informational") else "FAIL"))
        units = f" {escape(str(c.get('units')))}" if c.get("units") else ""
        rows.append(
            f"<tr><td>{status}</td><td><code>{escape(str(c.get('name')))}</code></td>"
            f"<td class='num'>{num(c.get('value'))}{units}</td><td class='num'>{num(c.get('limit'))}{units}</td>"
            f"<td class='num'>{num(c.get('tol'))}</td><td class='num'>{num(c.get('worst_index'))}</td>"
            f"<td>{escape(str(c.get('detail') or ''))}</td></tr>"
        )
    errors = report.get("errors") or []
    error_html = (
        "<div class='errors'><h2 style='margin-top:14px'>Errors</h2>" + "".join(f"<pre>{escape(str(e))}</pre>" for e in errors) + "</div>"
        if errors else ""
    )
    return (
        "<section class='panel'><h2>Validation checks</h2><table><thead><tr><th></th><th>Check</th>"
        "<th>Worst value</th><th>Limit</th><th>Tol</th><th>Worst step</th><th>Detail</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>{error_html}</section>"
    )


def _scenario_description(scenario_dir: Path) -> str:
    """HTML description for a scenario: README.md, else case_params "requirement",
    else the markdown cells of a legacy per-scenario notebook."""
    readme = scenario_dir / "README.md"
    if readme.exists():
        return _markdown_to_html(readme.read_text(encoding="utf-8-sig", errors="replace"))
    requirement = _read_json(scenario_dir / "case_params.json", {}).get("requirement")
    if requirement:
        return _markdown_to_html(str(requirement))
    return _extract_notebook_markdown(scenario_dir / f"{scenario_dir.name}_notebook.ipynb")


def _extract_notebook_markdown(notebook_path: Path) -> str:
    """Extract markdown cells from a notebook and return as HTML."""
    if not notebook_path.exists():
        return ""
    try:
        nb_data = json.loads(notebook_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return ""
    if not isinstance(nb_data, dict):
        return ""
    texts = []
    for cell in nb_data.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", [])
        texts.append("".join(source) if isinstance(source, list) else str(source))
    return "".join(_markdown_to_html(t) for t in texts if t.strip())


_CODE_OR_MATH = re.compile(r"(```.*?```|`[^`\n]+`)|(\$\$.+?\$\$|\$[^$\n]+?\$)", re.DOTALL)


def _markdown_to_html(text: str) -> str:
    """Render markdown (tables, lists, code blocks) to HTML, leaving $...$ math for MathJax.

    Math is swapped for placeholders before rendering so markdown cannot mangle it (underscores,
    asterisks), and restored afterwards; dollar signs inside code are left alone.
    """
    try:
        import mistune
    except ImportError:
        return _simple_markdown_to_html(text)
    math = []

    def protect(match):
        if match.group(1):  # code span or fence: keep as-is
            return match.group(1)
        math.append(match.group(2))
        return f"MATHPLACEHOLDER{len(math) - 1}X"

    rendered = mistune.create_markdown(escape=True, plugins=["table", "strikethrough"])(_CODE_OR_MATH.sub(protect, text))
    for i, tex in enumerate(math):
        rendered = rendered.replace(f"MATHPLACEHOLDER{i}X", escape(tex))
    return rendered


def _simple_markdown_to_html(text: str) -> str:
    """Fallback without mistune: headers, bold and paragraphs, preserving math and code."""
    # Step 1: Protect backtick code by replacing with placeholders
    code_blocks = {}

    def protect_code(match):
        placeholder = f"__CODE_BLOCK_{len(code_blocks)}__"
        code_blocks[placeholder] = f"<code>{escape(match.group(1))}</code>"
        return placeholder

    text = re.sub(r'`([^`]+)`', protect_code, text)

    # Step 2: Protect LaTeX math by replacing with placeholders
    math_blocks = {}

    def protect_math(match):
        placeholder = f"__MATH_BLOCK_{len(math_blocks)}__"
        math_blocks[placeholder] = match.group(0)  # Keep as-is
        return placeholder

    text = re.sub(r'\$\$.*?\$\$', protect_math, text, flags=re.DOTALL)
    text = re.sub(r'\$[^\$]*\$', protect_math, text)

    # Step 3: HTML escape the text, then restore protected blocks
    text = escape(text)
    for placeholder, code_html in code_blocks.items():
        text = text.replace(escape(placeholder), code_html)
    for placeholder, math_latex in math_blocks.items():
        text = text.replace(escape(placeholder), math_latex)

    # Step 4: Headers (line start), bold, then paragraphs split on blank lines
    text = re.sub(r'^### (.*?)$', r'<h3>\1</h3>', text, flags=re.MULTILINE)
    text = re.sub(r'^## (.*?)$', r'<h2>\1</h2>', text, flags=re.MULTILINE)
    text = re.sub(r'^# (.*?)$', r'<h1>\1</h1>', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'__(.*?)__', r'<strong>\1</strong>', text)
    paragraphs = (para.strip() for para in text.split("\n\n"))
    return "".join("<p>" + para.replace("\n", "<br/>") + "</p>" for para in paragraphs if para)


def _read_manifest(manifest_path: Path) -> dict[str, Any]:
    default = {"families": []}
    payload = _read_json(manifest_path, default)
    if not isinstance(payload, dict):
        return default
    families = payload.get("families")
    if not isinstance(families, list):
        return default

    normalized: list[dict[str, Any]] = []
    for item in families:
        if not isinstance(item, dict):
            continue
        family_id = str(item.get("family_id") or "").strip()
        if not family_id:
            continue
        scenarios = item.get("scenarios")
        if not isinstance(scenarios, list):
            scenarios = item.get("variants")
        if not isinstance(scenarios, list):
            scenarios = []
        normalized.append(
            {
                "family_id": family_id,
                "label": str(item.get("label") or family_id),
                "description": str(item.get("description") or ""),
                "scenarios": [str(s).strip() for s in scenarios if str(s).strip()],
                "parameter_sets": item.get("parameter_sets") if isinstance(item.get("parameter_sets"), list) else [],
            }
        )
    return {"families": normalized}


def _family_lookup(manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    families: dict[str, dict[str, Any]] = {}
    scenario_to_family: dict[str, str] = {}
    for family in manifest.get("families", []):
        fid = str(family.get("family_id") or "")
        if not fid:
            continue
        families[fid] = family
        for scenario in family.get("scenarios", []):
            scenario_to_family[str(scenario)] = fid
    return families, scenario_to_family


def _infer_root_from_scenario(scenario_path: Path) -> Path:
    scenario_path = scenario_path.resolve()
    for p in [scenario_path] + list(scenario_path.parents):
        if p.name == "scenarios":
            return p.parent
    return scenario_path.parent


def _derive_parent_case(case_dir: Path, case_params: dict[str, Any], report: dict[str, Any]) -> str:
    parent = str(case_params.get("constraint_label") or report.get("constraint_label") or "").strip()
    if parent:
        return parent
    name = case_dir.name
    if "__" in name:
        return name.split("__", 1)[0]
    return name


def _iter_case_dirs(scenarios_dir: Path) -> list[Path]:
    ignore = {"figs", "runs", "__pycache__"}
    found: list[Path] = []
    for p in scenarios_dir.rglob("*"):
        if not p.is_dir() or p.name.startswith(".") or p.name in ignore:
            continue
        if (p / "report.json").exists() or (p / "case_params.json").exists():
            found.append(p)
    found.sort()
    return found


def ensure_results_layout(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "scenarios").mkdir(parents=True, exist_ok=True)
    (root / "archive").mkdir(parents=True, exist_ok=True)
    (root / "archive" / "scenarios").mkdir(parents=True, exist_ok=True)
    (root / "dashboards").mkdir(parents=True, exist_ok=True)
    (root / "dashboards" / "_pages" / "scenarios").mkdir(parents=True, exist_ok=True)
    (root / "dashboards" / "_pages" / "families").mkdir(parents=True, exist_ok=True)
    (root / "dashboards" / "scenarios").mkdir(parents=True, exist_ok=True)


def ensure_manifest(root: Path) -> dict[str, Any]:
    manifest_path = root / "scenario_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(DEFAULT_MANIFEST, indent=2), encoding="utf-8")
        return DEFAULT_MANIFEST

    manifest = _read_manifest(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("families"), list):
        manifest_path.write_text(json.dumps(DEFAULT_MANIFEST, indent=2), encoding="utf-8")
        return DEFAULT_MANIFEST

    return manifest


def _extract_case_summary(root: Path, case_dir: Path) -> dict[str, Any]:
    report_path = case_dir / "report.json"
    case_params_path = case_dir / "case_params.json"
    report = _read_json(report_path, {}) if report_path.exists() else {}
    case_params = _read_json(case_params_path, {}) if case_params_path.exists() else {}
    scenarios_dir = root / "scenarios"
    rel_case_path = case_dir.relative_to(scenarios_dir).as_posix() if case_dir.is_relative_to(scenarios_dir) else case_dir.name
    parent_case = _derive_parent_case(
        case_dir,
        case_params if isinstance(case_params, dict) else {},
        report if isinstance(report, dict) else {},
    )

    label = report.get("constraint_label") or report.get("case") or case_dir.name
    solve_status = _norm_status(report.get("solve_status", "UNKNOWN"))

    validation = report.get("validation") if isinstance(report.get("validation"), dict) else {}
    validation_status_raw = validation.get("status")
    if validation_status_raw is None and "all_pass" in validation:
        validation_status_raw = "PASS" if bool(validation.get("all_pass")) else "FAIL"
    if validation_status_raw is None and "all_pass" in report:
        validation_status_raw = "PASS" if bool(report.get("all_pass")) else "FAIL"
    validation_status = _norm_status(validation_status_raw)

    if validation_status == "UNKNOWN":
        overall = solve_status if solve_status in {"PASS", "FAIL"} else "UNKNOWN"
    elif solve_status == "FAIL" and validation_status == "PASS":
        overall = "WARN"
    elif validation_status == "PASS":
        overall = "PASS"
    else:
        overall = "FAIL"

    figs_dir = case_dir / "figs"
    fig_count = len(list(figs_dir.glob("*.png"))) if figs_dir.exists() else 0

    checks_total = 0
    checks_pass = 0
    if validation:
        keys = [k for k in validation.keys() if k not in {"all_pass", "status"}]
        checks_total = len(keys)
        checks_pass = sum(1 for k in keys if bool(validation.get(k)))

    dashboard_key = _dashboard_key(rel_case_path, root)
    dashboard_path = root / "dashboards" / "scenarios" / dashboard_key / "dashboard.html"
    
    # Extract parameter-based display name
    display_params = _extract_display_params(
        case_params if isinstance(case_params, dict) else {},
        case_dir.name
    )
    
    # Extract solve/validation details
    solve_detail, validation_detail = _extract_solve_validation_detail(
        report if isinstance(report, dict) else {}
    )
    
    return {
        "case_name": case_dir.name,
        "case_rel_path": rel_case_path,
        "case_key": _slug(rel_case_path),
        "parent_case": parent_case,
        "is_parameter_variant": case_dir.name != parent_case,
        "label": str(label),
        "display_params": display_params,
        "slug": _slug(rel_case_path),
        "dashboard_key": dashboard_key,
        "overall": overall,
        "solve_status": solve_status,
        "solve_detail": solve_detail,
        "validation_status": validation_status,
        "validation_detail": validation_detail,
        "checks_pass": checks_pass,
        "checks_total": checks_total,
        "fig_count": fig_count,
        "dashboard_path": dashboard_path,
        "report_path": report_path,
        "case_params_path": case_params_path,
        "report": report,
        "case_params": case_params,
    }


def _scenario_label_from_summary(summary: dict[str, Any]) -> str:
    label = str(summary.get("parent_case") or "").strip()
    if label:
        return label
    rel = str(summary.get("case_rel_path") or "")
    return rel.split("/", 1)[0] if rel else str(summary.get("case_name") or "ungrouped")


def _is_parameterized_run(summary: dict[str, Any]) -> bool:
    rel = str(summary.get("case_rel_path") or "")
    return "/runs/" in rel


def _run_tag_from_summary(summary: dict[str, Any]) -> str:
    rel = str(summary.get("case_rel_path") or "")
    parts = [p for p in rel.split("/") if p]
    if "runs" in parts:
        idx = parts.index("runs")
        if idx + 2 < len(parts):
            return parts[idx + 2]
    return str(summary.get("case_name") or "run")


def _parameter_text_from_case_params(case_params: Any) -> str:
    if not isinstance(case_params, dict):
        return "(none)"

    ignore = {"constraint_label", "initial_state_roe", "default_final_state_roe", "requirement"}
    items = [(k, v) for k, v in sorted(case_params.items()) if k not in ignore]
    if not items:
        return "(none)"

    parts = [f"{k}={_fmt_value(v)}" for k, v in items]
    return ", ".join(parts)


def check_scenario_status(scenario_path: Path) -> bool:
    return (scenario_path / "report.json").exists()


def generate_scenario_dashboard(
    scenario_path: Path,
    scenario_manifest: dict[str, Any],
    family_to_cases: dict[str, list[dict[str, Any]]] | None = None,
    is_fallback: bool = False,
) -> Path:
    scenario_path = scenario_path.resolve()
    root = _infer_root_from_scenario(scenario_path)
    ensure_results_layout(root)

    if scenario_path.parent == root:
        target = root / "scenarios" / scenario_path.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            scenario_path.rename(target)
            scenario_path = target
        else:
            scenario_path = target

    scenario_path.mkdir(parents=True, exist_ok=True)
    scenarios_dir = root / "scenarios"
    rel_case_path = scenario_path.relative_to(scenarios_dir).as_posix() if scenario_path.is_relative_to(scenarios_dir) else scenario_path.name
    dashboard_key = _dashboard_key(rel_case_path, root)
    dashboards_scenarios = root / "dashboards" / "scenarios" / dashboard_key
    dashboards_scenarios.mkdir(parents=True, exist_ok=True)

    if not isinstance(scenario_manifest, dict):
        scenario_manifest = ensure_manifest(root)
    families, scenario_to_family = _family_lookup(scenario_manifest)

    if is_fallback:
        summary = {
            "case_name": scenario_path.name,
            "case_rel_path": rel_case_path,
            "case_key": _slug(rel_case_path),
            "parent_case": scenario_path.name.split("__", 1)[0] if "__" in scenario_path.name else scenario_path.name,
            "is_parameter_variant": "__" in scenario_path.name,
            "label": scenario_path.name,
            "display_params": scenario_path.name,
            "slug": _slug(rel_case_path),
            "dashboard_key": dashboard_key,
            "overall": "UNKNOWN",
            "solve_status": "UNKNOWN",
            "solve_detail": "",
            "validation_status": "UNKNOWN",
            "validation_detail": "",
            "checks_pass": 0,
            "checks_total": 0,
            "fig_count": 0,
            "dashboard_path": dashboards_scenarios / "dashboard.html",
            "report_path": scenario_path / "report.json",
            "case_params_path": scenario_path / "case_params.json",
            "report": {},
            "case_params": _read_json(scenario_path / "case_params.json", {}),
        }
    else:
        summary = _extract_case_summary(root, scenario_path)

    parent_case_name = str(summary.get("parent_case") or "")
    # Manifest takes precedence: try scenario name first, then parent_case (handles run sub-folders
    # whose name is not listed in the manifest but whose constraint_label is).
    family_id = (
        scenario_to_family.get(scenario_path.name)
        or scenario_to_family.get(parent_case_name)
        or parent_case_name
        or "ungrouped"
    )
    family_meta = families.get(family_id, {})
    summary["family_id"] = family_id
    summary["family_label"] = str(family_meta.get("label") or family_id)

    html = _render_run_page(summary, scenario_path, root, is_fallback)
    out_path = dashboards_scenarios / "dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


# --- Run page ----------------------------------------------------------------------------

# Standard dashboard figures, grouped by what they show. Scenario figures (any other PNG) come first.
RUN_FIGURE_GROUPS = [
    ("Trajectory", [
        ("dashboard_plane_rt", "R–T plane (along-track vs radial)"),
        ("dashboard_plane_tn", "T–N plane (along-track vs cross-track)"),
        ("dashboard_plane_rn", "R–N plane (cross-track vs radial)"),
        # figure names from runs made before figures.py
        ("dashboard_pretty_1", "R-T plane (along-track vs radial)"),
        ("dashboard_pretty_2", "T-N plane (along-track vs cross-track)"),
    ]),
    ("Metrics", [
        ("dashboard_range", "Range to target"),
        ("dashboard_speed", "Relative speed"),
        ("dashboard_burns", "Impulsive maneuvers"),
        ("dashboard_components", "RTN position and velocity"),
        ("dashboard_relative_distance", "Range to target"),
        ("dashboard_pretty_3", "Velocity components"),
        ("dashboard_pretty_4", "Control inputs"),
    ]),
    ("Solver diagnostics", [
        ("dashboard_iter_3d", "3D trajectory by SCP iteration"),
        ("dashboard_iter_subplots", "ROE and RTN states by SCP iteration"),
        ("dashboard_fuel_iterations", "Fuel by SCP iteration"),
        ("dashboard_slack_debug", "Slack and penalty diagnostics"),
    ]),
]

RUN_PAGE_CSS = """
:root{--bg:#f4f3ef;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e4e2dc;--accent:#1f6fc7;
--good:#0ca30c;--good-text:#006300;--warn:#fab219;--warn-text:#7a5500;--crit:#d03b3b;--crit-text:#a3292a}
*{box-sizing:border-box} body{margin:0;font-family:"Segoe UI",system-ui,sans-serif;color:var(--ink);background:var(--bg);font-size:14px;line-height:1.5}
a{color:var(--accent)} .wrap{max-width:1280px;margin:0 auto;padding:20px}
.crumbs{margin-bottom:10px;color:var(--ink2)} .crumbs a{text-decoration:none;font-weight:600}
.final-banner{margin:-4px 0 12px;padding:8px 12px;border-radius:8px;background:#1f6fc7;color:#fff;font-size:.95rem}
.not-final{margin:-4px 0 12px;padding:6px 12px;border-radius:8px;background:#f0efec;color:var(--ink2);font-size:.88rem}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-top:14px}
h1{font-size:1.5rem;margin:0} h2{font-size:1.05rem;margin:0 0 10px} .sub{color:var(--ink2);margin-top:4px}
.requirement{margin:10px 0 0;color:var(--ink);max-width:90ch}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px}
.tile{border:1px solid var(--line);border-radius:10px;padding:8px 14px;min-width:130px;background:#fff}
.tile .label{color:var(--ink2);font-size:.78rem} .tile .value{font-size:1.2rem;font-weight:600;font-variant-numeric:tabular-nums}
.tile .note{color:var(--muted);font-size:.8rem}
.pill{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--line);border-radius:999px;padding:1px 9px;font-size:.82rem;font-weight:600;background:#fff}
.pill .ic{font-weight:700}
.pill.ok{color:var(--good-text)} .pill.ok .ic{color:var(--good)}
.pill.bad{color:var(--crit-text)} .pill.bad .ic{color:var(--crit)}
.pill.warn{color:var(--warn-text)} .pill.warn .ic{color:var(--warn)}
.pill.muted{color:var(--ink2)}
table{width:100%;border-collapse:collapse} th,td{border-bottom:1px solid var(--line);text-align:left;padding:7px 8px;vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:.82rem} td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.figgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
figure{margin:0;border:1px solid var(--line);border-radius:10px;background:#fff;overflow:hidden}
figure button{display:block;width:100%;padding:0;border:0;background:#fff;cursor:zoom-in}
figure img{display:block;width:100%;height:auto}
figcaption{padding:8px 12px;border-top:1px solid var(--line);font-weight:600}
figcaption span{display:block;font-weight:400;color:var(--muted);font-size:.78rem}
details>summary{cursor:pointer;font-weight:600;font-size:1.05rem}
details[open]>summary{margin-bottom:10px}
.readme{max-width:95ch} .readme h1{font-size:1.2rem} .readme h2{font-size:1.05rem;margin-top:18px}
.readme table{width:auto} .readme pre{background:#f0efec;padding:10px 12px;border-radius:8px;overflow-x:auto}
code{font-family:Consolas,"Cascadia Mono",monospace;font-size:.88em;background:#f0efec;padding:0 3px;border-radius:3px}
pre code{background:none;padding:0}
.files a{margin-right:16px;font-weight:600}
pre.raw{white-space:pre-wrap;background:#f0efec;padding:10px 12px;border-radius:8px;font-size:.8rem;max-height:480px;overflow:auto}
.errors pre{white-space:pre-wrap;background:#fbeaea;border:1px solid #f1c7c7;padding:10px;border-radius:8px;font-size:.8rem}
dialog{border:0;padding:0;border-radius:10px;max-width:96vw;max-height:94vh;box-shadow:0 10px 40px rgba(0,0,0,.35)}
dialog img{display:block;max-width:96vw;max-height:88vh}
dialog p{margin:0;padding:8px 12px;font-weight:600;background:#fff}
dialog::backdrop{background:rgba(0,0,0,.6)}
"""

RUN_PAGE_SCRIPT = """
<dialog id="lightbox" onclick="this.close()"><img alt=""><p></p></dialog>
<script>
document.querySelectorAll('figure button').forEach(function (b) {
  b.addEventListener('click', function () {
    var d = document.getElementById('lightbox');
    d.querySelector('img').src = b.querySelector('img').src;
    d.querySelector('p').textContent = b.dataset.caption;
    d.showModal();
  });
});
</script>
"""

_STATUS_ICON = {"ok": "✓", "bad": "✗", "warn": "!", "muted": "?"}


def _run_rel(summary: dict[str, Any]) -> str | None:
    """'<case>/<test>' of a run under scenarios/<label>/runs/, or None for non-run folders."""
    rel = str(summary.get("case_rel_path") or "")
    return rel.split("/runs/", 1)[1] if "/runs/" in rel else None


def _final_run_of(root: Path, scenario_label: str) -> str | None:
    """The run marked final (run_scenario.py --final / --mark-final), as '<case>/<test>'."""
    data = _read_json(root / "scenarios" / scenario_label / "final_run.json", {})
    return data.get("run") if isinstance(data, dict) else None


def _status_pill(status: str) -> str:
    cls = _status_class(status)
    return f"<span class='pill {cls}'><span class='ic' aria-hidden='true'>{_STATUS_ICON.get(cls, '?')}</span>{escape(str(status))}</span>"


def _embedded_png(path: Path) -> str:
    """PNG as a data URI. Embedding keeps run pages self-contained and avoids browsers failing to
    load image files whose full path exceeds Windows' 260-character limit."""
    raw = str(path.resolve())
    long = Path("\\\\?\\" + raw) if os.name == "nt" and not raw.startswith("\\\\?\\") else path
    return "data:image/png;base64," + base64.b64encode(long.read_bytes()).decode("ascii")


def _figure_card(src: str, title: str, filename: str) -> str:
    return (
        f"<figure><button type='button' data-caption='{escape(title)}' aria-label='Enlarge {escape(title)}'>"
        f"<img src='{src}' alt='{escape(title)}'></button>"
        f"<figcaption>{escape(title)}<span>{escape(filename)}</span></figcaption></figure>"
    )


def _figure_sections(figs_dir: Path, rel_prefix: str) -> str:
    figs = sorted(figs_dir.glob("*.png")) if figs_dir.exists() else []
    if not figs:
        return ""
    known = {}
    for group, entries in RUN_FIGURE_GROUPS:
        for rank, (prefix, title) in enumerate(entries):
            known[prefix] = (group, title, rank)

    def classify(fig: Path):
        for prefix, (group, title, rank) in known.items():
            if fig.stem == prefix or fig.stem.startswith(prefix + "_"):
                suffix = fig.stem[len(prefix):].lstrip("_")
                return group, title + (f" ({suffix})" if suffix not in ("", "1") else ""), rank
        return "Scenario figures", fig.stem.replace("_", " ").strip().capitalize(), 0

    # within a group, figures follow the order of RUN_FIGURE_GROUPS, not the file names
    figs = sorted(figs, key=lambda f: (classify(f)[2], f.name))
    grouped: dict[str, list[str]] = {}
    for fig in figs:
        group, title, _ = classify(fig)
        try:
            src = _embedded_png(fig)
        except OSError:
            src = escape(f"{rel_prefix}/{fig.name}")  # fall back to a relative link
        grouped.setdefault(group, []).append(_figure_card(src, title, fig.name))
    order = ["Scenario figures"] + [g for g, _ in RUN_FIGURE_GROUPS]
    parts = []
    for group in order:
        if group not in grouped:
            continue
        cards = f"<div class='figgrid'>{''.join(grouped[group])}</div>"
        if group == "Solver diagnostics":
            parts.append(f"<section class='panel'><details><summary>{group}</summary>{cards}</details></section>")
        else:
            parts.append(f"<section class='panel'><h2>{group}</h2>{cards}</section>")
    return "".join(parts)


def _format_param(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt_value(v) for v in value) + "]"
    return _fmt_value(value)


def _render_run_page(summary: dict[str, Any], scenario_path: Path, root: Path, is_fallback: bool) -> str:
    report = summary.get("report") or {}
    params = summary.get("case_params") or report.get("parameters") or {}
    scenario_label = _scenario_label_from_summary(summary)
    rel = summary["case_rel_path"]
    run_name = _run_tag_from_summary(summary) if _is_parameterized_run(summary) else rel
    case_name = rel.split("/")[-2] if _is_parameterized_run(summary) else ""
    solver = report.get("solver") if isinstance(report.get("solver"), dict) else {}
    iterations = solver.get("iterations")
    checks = f"{summary['checks_pass']}/{summary['checks_total']}" if summary["checks_total"] else "-"
    requirement = str(params.get("requirement") or "") if isinstance(params, dict) else ""

    tiles = "".join([
        f"<div class='tile'><div class='label'>Overall</div><div class='value'>{_status_pill(summary['overall'])}</div></div>",
        f"<div class='tile'><div class='label'>Solve</div><div class='value'>{_status_pill(summary['solve_status'])}</div>"
        f"<div class='note'>{escape(str(solver.get('status') or report.get('solve_status') or ''))}"
        f"{f' &middot; {iterations} iterations' if iterations is not None else ''}</div></div>",
        f"<div class='tile'><div class='label'>Validation</div><div class='value'>{_status_pill(summary['validation_status'])}</div></div>",
        f"<div class='tile'><div class='label'>Checks passed</div><div class='value'>{checks}</div></div>",
        f"<div class='tile'><div class='label'>Figures</div><div class='value'>{summary['fig_count']}</div></div>",
    ])

    if is_fallback:
        body = ("<section class='panel'><h2>Not run yet</h2><p>Run "
                f"<code>run_scenario.py {escape(scenario_label)}</code> to solve and validate this scenario.</p></section>")
    else:
        body = _checks_table(report) + _figure_sections(scenario_path / "figs", f"../../../scenarios/{rel}/figs")

    description = _scenario_description(root / "scenarios" / scenario_label)
    description_html = (
        f"<section class='panel'><details open><summary>Scenario description</summary><div class='readme'>{description}</div></details></section>"
        if description else ""
    )

    shown = {k: v for k, v in params.items() if k not in {"constraint_label", "requirement"}} if isinstance(params, dict) else {}
    states = {k: shown.pop(k) for k in ("initial_state_roe", "default_final_state_roe") if k in shown}
    param_rows = "".join(f"<tr><th>{escape(str(k))}</th><td class='num'>{escape(_format_param(v))}</td></tr>" for k, v in sorted(shown.items()))
    state_rows = "".join(f"<tr><th>{escape(k)}</th><td class='num'>{escape(_format_param(v))}</td></tr>" for k, v in states.items())
    params_html = (
        "<section class='panel'><h2>Parameters</h2><table><tbody>"
        f"{param_rows or '<tr><td>No constraint parameters.</td></tr>'}{state_rows}</tbody></table></section>"
    )

    base = f"../../../scenarios/{escape(rel)}"
    raw = escape(json.dumps(report, indent=2)) if report else ""
    files_html = (
        "<section class='panel'><h2>Files</h2><div class='files'>"
        f"<a href='{base}/report.json'>report.json</a><a href='{base}/case_params.json'>case_params.json</a>"
        f"<a href='{base}/solver_log.txt'>solver_log.txt</a></div>"
        + (f"<details style='margin-top:12px'><summary style='font-size:.9rem'>Raw report.json</summary><pre class='raw'>{raw}</pre></details>" if raw else "")
        + "</section>"
    )

    subtitle = f"Run {escape(case_name + '/' if case_name else '')}<strong>{escape(run_name)}</strong>"

    final_run = _final_run_of(root, scenario_label)
    this_run = _run_rel(summary)
    if final_run and this_run == final_run:
        final_html = ("<div class='final-banner'><strong>&#9733; Final run</strong> &mdash; this is the run put forward "
                      "as the scenario's result.</div>")
    elif final_run:
        key = _dashboard_key(f"{scenario_label}/runs/{final_run}", root)
        final_html = (f"<div class='not-final'>Not the final run. The final run is "
                      f"<a href='../{escape(key)}/dashboard.html'>{escape(final_run)}</a>.</div>")
    else:
        final_html = "<div class='not-final'>No run of this scenario has been marked final yet.</div>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(scenario_label)} | run {escape(run_name)}</title><style>{RUN_PAGE_CSS}</style>{MATHJAX}</head><body><div class="wrap">
<div class="crumbs"><a href="../../master_dashboard.html">All scenarios</a> / <a href="../../_pages/scenarios/{escape(_slug(scenario_label))}.html">{escape(scenario_label)}</a> / run {escape(run_name)}</div>
<section class="panel">{final_html}<h1>{escape(scenario_label)}</h1><div class="sub">{subtitle}</div>
{f'<p class="requirement">{escape(requirement)}</p>' if requirement else ''}
<div class="tiles">{tiles}</div></section>
{body}
{description_html}
{params_html}
{files_html}
</div>{RUN_PAGE_SCRIPT}</body></html>"""


def _collect_cases(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    ensure_results_layout(root)
    scenarios_dir = root / "scenarios"
    manifest = ensure_manifest(root)
    # Manifest takes precedence: look up explicit family membership by scenario name or parent.
    _, manifest_s2f = _family_lookup(manifest)
    families: dict[str, dict[str, Any]] = {}

    cases: list[dict[str, Any]] = []
    if scenarios_dir.exists():
        for child in _iter_case_dirs(scenarios_dir):
            summary = _extract_case_summary(root, child)
            parent_case = str(summary.get("parent_case") or "ungrouped")
            # Check manifest first: scenario name, then parent case (handles run sub-folders).
            family_id = (
                manifest_s2f.get(child.name)
                or manifest_s2f.get(parent_case)
                or parent_case
            )
            family_meta = families.setdefault(
                family_id,
                {
                    "family_id": family_id,
                    "label": family_id,
                    "description": f"Parameter variants for parent case '{family_id}'.",
                    "scenarios": [],
                    "parameter_sets": [],
                },
            )
            summary["family_id"] = family_id
            summary["family_label"] = str(family_meta.get("label") or family_id)
            summary["family_link"] = f"../families/{_slug(family_id)}.html"
            summary["scenario_link_master"] = f"_pages/scenarios/{summary['slug']}.html"
            summary["scenario_link_from_family"] = f"../scenarios/{summary['slug']}.html"
            summary["scenario_link_local"] = f"{summary['slug']}.html"
            cases.append(summary)

    family_to_cases: dict[str, list[dict[str, Any]]] = {fid: [] for fid in families.keys()}
    for c in cases:
        family_to_cases.setdefault(c["family_id"], []).append(c)
    for _, group in family_to_cases.items():
        group.sort(key=lambda x: x["case_rel_path"])

    return cases, families, family_to_cases


def _prune_scenario_dashboard_dirs(root: Path, cases: list[dict[str, Any]]) -> None:
    scenarios_dash_dir = root / "dashboards" / "scenarios"
    if not scenarios_dash_dir.exists():
        return

    active_slugs = {_dashboard_key(str(c["case_rel_path"]), root) for c in cases}
    for child in scenarios_dash_dir.iterdir():
        if not child.is_dir():
            continue
        if child.name not in active_slugs:
            shutil.rmtree(child, ignore_errors=True)


def _write_manifest(root: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = root / "scenario_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _remove_scenarios_from_manifest(manifest: dict[str, Any], scenario_paths: list[str]) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        return DEFAULT_MANIFEST

    remove_set = {str(x).strip() for x in scenario_paths if str(x).strip()}
    remove_basename = {Path(x).name for x in remove_set}

    out_families: list[dict[str, Any]] = []
    for family in manifest.get("families", []):
        if not isinstance(family, dict):
            continue
        scenarios = family.get("scenarios", [])
        if not isinstance(scenarios, list):
            scenarios = []
        kept = []
        for s in scenarios:
            s_str = str(s).strip()
            if not s_str:
                continue
            s_name = Path(s_str).name
            if s_str in remove_set or s_name in remove_basename:
                continue
            kept.append(s_str)

        fam = dict(family)
        fam["scenarios"] = kept
        out_families.append(fam)

    return {"families": out_families}


def _resolve_scenarios_for_archive(root: Path, scenario_names: list[str] | None, archive_all: bool) -> list[Path]:
    scenarios_dir = root / "scenarios"
    if not scenarios_dir.exists():
        return []

    if archive_all:
        candidates = [p for p in scenarios_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        return sorted(candidates)

    if not scenario_names:
        return []

    resolved: list[Path] = []
    for raw in scenario_names:
        token = str(raw).strip()
        if not token:
            continue

        rel_candidate = scenarios_dir / token
        if rel_candidate.exists() and rel_candidate.is_dir():
            resolved.append(rel_candidate.resolve())
            continue

        name_matches = [p for p in scenarios_dir.rglob(token) if p.is_dir()]
        if len(name_matches) == 1:
            resolved.append(name_matches[0].resolve())
            continue

        basename_matches = [p for p in scenarios_dir.rglob("*") if p.is_dir() and p.name == token]
        if len(basename_matches) == 1:
            resolved.append(basename_matches[0].resolve())
            continue

    # preserve order, deduplicate
    unique: list[Path] = []
    seen = set()
    for p in resolved:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return unique


def archive_scenarios(
    root_dir: str | Path,
    scenario_names: list[str] | None = None,
    *,
    archive_all: bool = False,
    scrub_manifest: bool = True,
    regenerate_dashboards: bool = True,
) -> dict[str, Any]:
    """Archive scenarios by moving them under archive/scenarios and refresh live dashboards.

    Args:
        root_dir: RPOD integration root directory.
        scenario_names: Specific scenario folder names or relative paths under scenarios/.
        archive_all: If True, archive all top-level scenario folders.
        scrub_manifest: Remove archived scenario references from scenario_manifest.json.
        regenerate_dashboards: Rebuild master/family/scenario pages after archive.
    """
    root = Path(root_dir).resolve()
    ensure_results_layout(root)
    manifest = ensure_manifest(root)

    to_archive = _resolve_scenarios_for_archive(root, scenario_names, archive_all)
    archived_rel_paths: list[str] = []
    skipped: list[str] = []

    archive_root = root / "archive" / "scenarios"
    archive_root.mkdir(parents=True, exist_ok=True)
    scenarios_root = root / "scenarios"

    for src in to_archive:
        if not src.exists() or not src.is_dir():
            skipped.append(str(src))
            continue
        if not src.is_relative_to(scenarios_root):
            skipped.append(str(src))
            continue

        rel = src.relative_to(scenarios_root)
        dst = archive_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            dst = dst.parent / f"{dst.name}__archived_{stamp}"

        shutil.move(str(src), str(dst))
        archived_rel_paths.append(rel.as_posix())

    manifest_path = root / "scenario_manifest.json"
    if scrub_manifest and archived_rel_paths:
        updated_manifest = _remove_scenarios_from_manifest(manifest, archived_rel_paths)
        _write_manifest(root, updated_manifest)

    if regenerate_dashboards:
        generate_master_dashboard(root)

    return {
        "root": str(root),
        "archived_count": len(archived_rel_paths),
        "archived": archived_rel_paths,
        "skipped": skipped,
        "manifest_path": str(manifest_path),
        "master_dashboard": str(root / "dashboards" / "master_dashboard.html"),
    }


def _write_scenario_pages(root: Path, cases: list[dict[str, Any]]) -> None:
    out_dir = root / "dashboards" / "_pages" / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.html"):
        old.unlink(missing_ok=True)

    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        key = _scenario_label_from_summary(c)
        by_scenario.setdefault(key, []).append(c)

    for scenario_label, group in sorted(by_scenario.items(), key=lambda kv: kv[0]):
        run_cases = [c for c in group if _is_parameterized_run(c)]
        run_cases.sort(key=lambda c: str(c.get("case_rel_path") or ""))

        tested_cases = [
            c for c in run_cases
            if c.get("report_path") is not None and c["report_path"].exists()
        ]

        notebook_markdown = _scenario_description(root / "scenarios" / scenario_label)

        final_run = _final_run_of(root, scenario_label)
        tested_cases = sorted(tested_cases, key=lambda c: _run_rel(c) != final_run)  # final run first
        run_rows: list[str] = []
        for c in tested_cases:
            run_tag = _run_tag_from_summary(c)
            param_text = _parameter_text_from_case_params(c.get("case_params") or c.get("report", {}).get("parameters") or {})
            is_final = final_run is not None and _run_rel(c) == final_run
            final_badge = (" <span style='display:inline-block;margin-left:6px;padding:1px 8px;border-radius:999px;"
                           "background:#1f6fc7;color:#fff;font-size:.75rem;font-weight:700'>&#9733; FINAL</span>") if is_final else ""
            run_rows.append(
                ("<tr style='background:#eef5fd'>" if is_final else "<tr>")
                + f"<td><strong>{escape(run_tag)}</strong>{final_badge}</td>"
                f"<td style='font-size:.9rem;color:#555;line-height:1.45'>{escape(param_text)}</td>"
                f"<td><span class='pill {_status_class(c['solve_status'])}'>{escape(c['solve_status'])}</span></td>"
                f"<td><span class='pill {_status_class(c['validation_status'])}'>{escape(c['validation_status'])}</span></td>"
                f"<td><span class='pill {_status_class(c['overall'])}'>{escape(c['overall'])}</span></td>"
                f"<td><a class='open-btn' href='../../scenarios/{escape(c['dashboard_key'])}/dashboard.html'>Open</a></td>"
                "</tr>"
            )

        if run_rows:
            rows_html = "".join(run_rows)
        else:
            rows_html = "<tr><td colspan='6'>No tested runs found yet for this scenario.</td></tr>"

        tested = len(tested_cases)
        solve_pass = sum(1 for c in tested_cases if c.get("solve_status") == "PASS")
        solve_fail = sum(1 for c in tested_cases if c.get("solve_status") == "FAIL")
        validation_pass = sum(1 for c in tested_cases if c.get("validation_status") == "PASS")
        validation_fail = sum(1 for c in tested_cases if c.get("validation_status") == "FAIL")

        description_block = ""
        if notebook_markdown:
            description_block = (
                "<section class='card'>"
                "<h2>Scenario Description</h2>"
                f"<div class='description'>{notebook_markdown}</div>"
                "</section>"
            )

        html = f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>{escape(scenario_label)}</title>
<style>
:root{{--line:#e6ddcf;--paper:#fffaf1;--cta:#0f6cbd;--ok:#1f7a53;--bad:#b23a2b;--warn:#8f6b00;--ink:#1f2430;--muted:#596273}}
*{{box-sizing:border-box}}
body{{font-family:\"IBM Plex Sans\",\"Segoe UI\",sans-serif;background:linear-gradient(145deg,#fff3dc 0%,#f7f3e8 45%,#eaf4ff 100%);color:var(--ink);margin:0}}
.wrap{{max-width:1300px;margin:0 auto;padding:22px}}
.card{{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:14px;margin-top:12px;box-shadow:0 4px 14px rgba(0,0,0,.04)}}
.hero{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}}
.muted{{color:var(--muted)}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-top:12px}}
.stat{{border:1px solid var(--line);border-radius:10px;padding:10px;background:#fff}}
.stat .k{{font-size:.78rem;color:var(--muted);text-transform:uppercase}}
.stat .v{{margin-top:3px;font-weight:800}}
.pill{{display:inline-block;border:1px solid currentColor;border-radius:999px;padding:2px 8px;font-size:.82rem}}
.ok{{color:var(--ok)}} .bad{{color:var(--bad)}} .warn{{color:var(--warn)}}
a{{color:var(--cta);text-decoration:none}}
.open-btn{{display:inline-block;text-decoration:none;border-radius:8px;background:var(--cta);color:#fff;padding:6px 10px;font-weight:700;font-size:.82rem}}
table{{width:100%;border-collapse:collapse;min-width:900px}}
th,td{{border-bottom:1px solid var(--line);text-align:left;padding:9px;vertical-align:top}}
th{{background:#faf6ef;position:sticky;top:0}}
.description p{{margin:.4rem 0;line-height:1.55}}
.description h1,.description h2,.description h3{{margin:.6rem 0 .35rem 0}}
</style>{MATHJAX}</head>
<body><div class='wrap'>
<section class='card'><div class='hero'><div><a href='../../master_dashboard.html'>Master Dashboard</a><h1 style='margin:.35rem 0'>{escape(scenario_label)}</h1><div class='muted'>Scenario-level view of tested parameterized runs</div></div></div>
<div class='stats'>
<div class='stat'><div class='k'>Tested Runs</div><div class='v'>{tested}</div></div>
<div class='stat'><div class='k'>Solve Pass/Fail</div><div class='v'><span class='pill ok'>{solve_pass}</span> / <span class='pill bad'>{solve_fail}</span></div></div>
<div class='stat'><div class='k'>Validation Pass/Fail</div><div class='v'><span class='pill ok'>{validation_pass}</span> / <span class='pill bad'>{validation_fail}</span></div></div>
</div></section>
{description_block}
<section class='card'><h2 style='margin-top:0'>Runs</h2><table><thead><tr><th>Run Tag</th><th>Parameters</th><th>Solve</th><th>Validate</th><th>Overall</th><th>Dashboard</th></tr></thead><tbody>{rows_html}</tbody></table></section>
</div></body></html>"""
        (out_dir / f"{_slug(scenario_label)}.html").write_text(html, encoding="utf-8")


def generate_scenario_page(scenario_label: str, root_path: Path, scenario_manifest: dict[str, Any] | None = None) -> Path:
    root = root_path.resolve()
    ensure_results_layout(root)
    _ = ensure_manifest(root)
    cases, _, _ = _collect_cases(root)
    _write_scenario_pages(root, cases)
    return root / "dashboards" / "_pages" / "scenarios" / f"{_slug(scenario_label)}.html"


def _write_family_pages(root: Path, family_to_cases: dict[str, list[dict[str, Any]]], families: dict[str, dict[str, Any]]) -> None:
    out_dir = root / "dashboards" / "_pages" / "families"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.html"):
        old.unlink(missing_ok=True)

    for fid, family_cases in family_to_cases.items():
        family_meta = families.get(fid, {})
        family_label = str(family_meta.get("label") or fid)
        
        # Try to find and extract markdown from parent notebook
        scenarios_dir = root / "scenarios"
        notebook_markdown = _scenario_description(scenarios_dir / fid)
        
        # Compute per-family statistics
        family_solve_pass = sum(1 for c in family_cases if c["solve_status"] == "PASS")
        family_validation_pass = sum(1 for c in family_cases if c["validation_status"] == "PASS")
        family_overall_pass = sum(1 for c in family_cases if c["overall"] == "PASS")
        family_total = len(family_cases)
        
        rows = []
        for c in family_cases:
            checks = f"{c['checks_pass']}/{c['checks_total']}" if c["checks_total"] > 0 else "-"
            detail_html = ""
            if c.get("solve_detail") or c.get("validation_detail"):
                detail_html = "<tr><td colspan='5' style='padding-top:0'><div style='background:#f5f5f5;padding:8px;border-radius:4px;font-size:.9rem'>"
                if c.get("solve_detail"):
                    detail_html += f"<div>{c['solve_detail']}</div>"
                if c.get("validation_detail"):
                    detail_html += f"<div style='margin-top:8px'>{c['validation_detail']}</div>"
                detail_html += "</div></td></tr>"
            
            rows.append(
                "<tr>"
                f"<td><a href='{escape(c['scenario_link_from_family'])}'><strong>{escape(c['display_params'])}</strong></a><div style='color:#888;font-size:.85rem'>{escape(c['label'])}</div></td>"
                f"<td><span class='pill {_status_class(c['overall'])}'>{escape(c['overall'])}</span></td>"
                f"<td>{checks}</td><td>{c['fig_count']}</td>"
                "</tr>"
                + detail_html
            )
        rows_html = "".join(rows) if rows else "<tr><td colspan='4'>No scenarios in this family.</td></tr>"
        
        notebook_section = ""
        if notebook_markdown:
            notebook_section = (
                f"<div class='panel'><h3>Case Description</h3><div style='color:#333;line-height:1.6'>{notebook_markdown}</div></div>"
            )
        
        stat_summary = f"<strong>{family_overall_pass} of {family_total}</strong> variants pass overall (solve: <strong>{family_solve_pass}/{family_total}</strong>, validation: <strong>{family_validation_pass}/{family_total}</strong>)"
        
        html = f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>{escape(family_label)}</title>
<style>:root{{--line:#e6ddcf;--paper:#fffaf1;--cta:#0f6cbd;--ok:#1f7a53;--bad:#b23a2b;--warn:#8f6b00}}body{{font-family:\"IBM Plex Sans\",\"Segoe UI\",sans-serif;background:#f5f3ec;margin:0}}.wrap{{max-width:1200px;margin:0 auto;padding:20px}}.panel{{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:12px;margin-top:12px}}.pill{{display:inline-block;border:1px solid currentColor;border-radius:999px;padding:2px 8px}}.ok{{color:var(--ok)}}.bad{{color:var(--bad)}}.warn{{color:var(--warn)}}a{{color:var(--cta);text-decoration:none}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid var(--line);text-align:left;padding:8px}}code{{background:#f5f5f5;padding:2px 4px;border-radius:3px;font-family:\"Courier New\",monospace}}</style>{MATHJAX}</head>
<body><div class='wrap'><div class='panel'><a href='../../master_dashboard.html'>Master Dashboard</a><h1>{escape(family_label)}</h1><p>{escape(str(family_meta.get('description') or ''))}</p><p style='background:#f9f7f5;padding:8px;border-radius:6px;margin-top:8px'>{stat_summary}</p></div>{notebook_section}<div class='panel'><table><thead><tr><th>Variant Parameters</th><th>Overall</th><th>Checks</th><th>Plots</th></tr></thead><tbody>{rows_html}</tbody></table></div></div></body></html>"""
        (out_dir / f"{_slug(fid)}.html").write_text(html, encoding="utf-8")


def generate_family_page(family_id: str, root_path: Path, scenario_manifest: dict[str, Any]) -> Path:
    root = root_path.resolve()
    ensure_results_layout(root)
    _ = ensure_manifest(root)
    _, families, family_to_cases = _collect_cases(root)
    _write_family_pages(root, family_to_cases, families)
    return root / "dashboards" / "_pages" / "families" / f"{_slug(family_id)}.html"


def generate_master_dashboard(root_dir: str | Path) -> Path:
    root = Path(root_dir).resolve()
    ensure_results_layout(root)
    _ = ensure_manifest(root)
    cases, families, family_to_cases = _collect_cases(root)
    _prune_scenario_dashboard_dirs(root, cases)

    for case in cases:
        manifest = ensure_manifest(root)
        generate_scenario_dashboard(
            root / "scenarios" / case["case_rel_path"],
            manifest,
            family_to_cases,
            is_fallback=not (root / "scenarios" / case["case_rel_path"] / "report.json").exists(),
        )

    _write_scenario_pages(root, cases)

    scenario_groups: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        s_label = _scenario_label_from_summary(c)
        scenario_groups.setdefault(s_label, []).append(c)

    scenario_rows = []
    for scenario_label, group in sorted(scenario_groups.items(), key=lambda kv: kv[0]):
        run_cases = [c for c in group if _is_parameterized_run(c)]
        tested = [c for c in run_cases if c.get("report_path") is not None and c["report_path"].exists()]
        solve_pass = sum(1 for c in tested if c.get("solve_status") == "PASS")
        solve_fail = sum(1 for c in tested if c.get("solve_status") == "FAIL")
        validate_pass = sum(1 for c in tested if c.get("validation_status") == "PASS")
        validate_fail = sum(1 for c in tested if c.get("validation_status") == "FAIL")

        scenario_rows.append(
            "<tr>"
            f"<td><strong>{escape(scenario_label)}</strong></td>"
            f"<td>{len(tested)}</td>"
            f"<td><span class='pill ok'>{solve_pass}</span> / <span class='pill bad'>{solve_fail}</span></td>"
            f"<td><span class='pill ok'>{validate_pass}</span> / <span class='pill bad'>{validate_fail}</span></td>"
            f"<td><a class='open-btn' href='_pages/scenarios/{escape(_slug(scenario_label))}.html'>Open runs</a></td>"
            "</tr>"
        )

    rows_html = "".join(scenario_rows) if scenario_rows else "<tr><td colspan='5'>No scenarios found.</td></tr>"
    total_scenarios = len(scenario_rows)
    total_runs = sum(1 for c in cases if _is_parameterized_run(c) and c.get("report_path") is not None and c["report_path"].exists())
    total_solve_pass = sum(1 for c in cases if _is_parameterized_run(c) and c.get("solve_status") == "PASS" and c.get("report_path") is not None and c["report_path"].exists())
    total_solve_fail = sum(1 for c in cases if _is_parameterized_run(c) and c.get("solve_status") == "FAIL" and c.get("report_path") is not None and c["report_path"].exists())
    total_validate_pass = sum(1 for c in cases if _is_parameterized_run(c) and c.get("validation_status") == "PASS" and c.get("report_path") is not None and c["report_path"].exists())
    total_validate_fail = sum(1 for c in cases if _is_parameterized_run(c) and c.get("validation_status") == "FAIL" and c.get("report_path") is not None and c["report_path"].exists())

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    html = f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>RPOD Case Master Dashboard</title>
<style>
:root{{--bg:#f5f3ec;--paper:#fffaf1;--ink:#1f2430;--muted:#616b7d;--line:#e6ddcf;--ok:#1f7a53;--bad:#b23a2b;--warn:#8f6b00;--cta:#0f6cbd}}
*{{box-sizing:border-box}} body{{margin:0;font-family:\"IBM Plex Sans\",\"Segoe UI\",Tahoma,sans-serif;color:var(--ink);background:linear-gradient(140deg,#fff2d9 0%,var(--bg) 40%,#ebf5ff 100%)}}
.wrap{{max-width:1400px;margin:0 auto;padding:22px}} .hero{{background:linear-gradient(135deg,#fffaf1,#eef7ff);border:1px solid var(--line);border-radius:16px;padding:18px}}
.kpis{{margin-top:14px;display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}} .kpi{{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:10px}}
.kpi .k{{color:var(--muted);font-size:.77rem;text-transform:uppercase}} .kpi .v{{margin-top:4px;font-weight:800}} .panel{{margin-top:14px;background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:12px;overflow-x:auto}}
.pill{{display:inline-block;border:1px solid currentColor;border-radius:999px;padding:2px 9px;font-size:.77rem;font-weight:700}} .ok{{color:var(--ok)}} .bad{{color:var(--bad)}} .warn{{color:var(--warn)}}
.open-btn{{display:inline-block;text-decoration:none;border-radius:8px;background:var(--cta);color:#fff;padding:6px 10px;font-weight:700;font-size:.82rem}} table{{width:100%;border-collapse:collapse;min-width:900px}} th,td{{border-bottom:1px solid var(--line);padding:10px 8px;text-align:left;vertical-align:top}}
</style>{MATHJAX}</head><body><div class='wrap'>
<section class='hero'><h1>RPOD Constraint Integration: Master Dashboard</h1><div>Generated {escape(stamp)} | Root: {escape(str(root))}</div>
<div class='kpis'><div class='kpi'><div class='k'>Scenarios</div><div class='v'>{total_scenarios}</div></div><div class='kpi'><div class='k'>Parameterized Runs Tested</div><div class='v'>{total_runs}</div></div><div class='kpi'><div class='k'>Solve Pass/Fail</div><div class='v'><span class='pill ok'>{total_solve_pass}</span> / <span class='pill bad'>{total_solve_fail}</span></div></div><div class='kpi'><div class='k'>Validate Pass/Fail</div><div class='v'><span class='pill ok'>{total_validate_pass}</span> / <span class='pill bad'>{total_validate_fail}</span></div></div></div></section>
<section class='panel'><h2>Scenarios</h2><table><thead><tr><th>Scenario</th><th>Parameterized Runs Tested</th><th>Solve Pass/Fail</th><th>Validate Pass/Fail</th><th>Open</th></tr></thead><tbody>{rows_html}</tbody></table></section>
</div></body></html>"""

    out_path = root / "dashboards" / "master_dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    inferred_root = Path(__file__).resolve().parents[4] / "OCP Gen Results" / "rpod-constraint-integration"
    generate_master_dashboard(inferred_root)
