import importlib.util
import importlib
import os
import sys
import json
from pathlib import Path
import numpy as np

from .run_scp import Test_RPOD


def _load_class_from_file(file_path, class_name="scvx_problem_setup"):
    path = Path(file_path).resolve()
    if not path.exists() and os.name == "nt" and not str(path).startswith("\\\\?\\"):
        path = Path("\\\\?\\" + str(path))  # beyond Windows' 260-character MAX_PATH
    if not path.exists():
        raise FileNotFoundError(f"Generated SCP file not found: {path}")

    # Load as a submodule of runtime_rpod.Optimization.SCP so relative imports
    # inside generated files (e.g. "from . import parameters") resolve.
    importlib.import_module("runtime_rpod.Optimization.SCP")
    module_name = f"runtime_rpod.Optimization.SCP.generated_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to create import spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    cls = getattr(module, class_name, None)
    if cls is None:
        raise RuntimeError(f"Class {class_name} not found in {path}")
    return cls


def _load_case_params_near_generated_file(file_path):
    params_path = Path(file_path).resolve().with_name("case_params.json")
    if not params_path.exists():
        return {}

    try:
        with open(params_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _as_roe_state(value, field_name):
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 6:
        raise ValueError(
            f"{field_name} must contain 6 numeric values (ROE state), got {arr.size}"
        )
    return arr.astype(float)


def _apply_case_state_overrides(test, case_params):
    if not isinstance(case_params, dict) or not case_params:
        return

    initial_state = case_params.get("initial_state_roe", None)
    default_final_state = case_params.get("default_final_state_roe", case_params.get("final_state_roe", None))

    if initial_state is None and default_final_state is None:
        return

    if initial_state is not None:
        test.roe0 = _as_roe_state(initial_state, "initial_state_roe")
    if default_final_state is not None:
        test.roe_f = _as_roe_state(default_final_state, "default_final_state_roe")

    # Keep current_obs aligned with any explicit case-level overrides.
    test.current_obs["state"] = np.asarray(test.roe0, dtype=float)
    test.current_obs["goal"] = np.asarray(test.roe_f, dtype=float)


def auto_execute_class_from_file(file_path, class_name="scvx_problem_setup", case_params=None):
    """Load a generated SCVX class from file and run the RPOD solver harness.

    case_params: this run's parameters; defaults to case_params.json next to the file.
    Scenario classes built on ScenarioSCP receive them as `p` in constraint_candidates.
    Returns a dictionary with solver artifacts used by the runner.
    """
    scvx_class = _load_class_from_file(file_path, class_name=class_name)
    if case_params is None:
        case_params = _load_case_params_near_generated_file(file_path)
    if hasattr(scvx_class, "case_params"):
        scvx_class.case_params = dict(case_params)

    test = Test_RPOD(scvx_class=scvx_class)
    _apply_case_state_overrides(test, case_params)
    test.setup_ocp()
    warm_start = test.get_warm_start()
    test.solve_problem()

    if isinstance(test.sol, tuple):
        sol_real, solver_log = test.sol
    else:
        sol_real, solver_log = test.sol, None

    solve_status = sol_real.get("status", "unknown") if isinstance(sol_real, dict) else "unknown"

    return {
        "test": test,
        "sol": sol_real,
        "solver_log": solver_log,
        "psi": test.ocp.psi,
        "tvec_sec": test.ocp.tvec_sec,
        "oec": test.oec,
        "warm_start_status": warm_start.get("status") if isinstance(warm_start, dict) else None,
        "solve_status": solve_status,
    }
