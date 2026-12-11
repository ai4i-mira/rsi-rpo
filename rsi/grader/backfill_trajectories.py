"""Recreate trajectory.npz for batch runs made before run_scenario.py saved it.

Re-solves each run's final run in memory: the agent's own scenario files with that run's case_params.json, on
this checkout's runtime (unchanged since the 50-prompt campaign). Writes the same file run_scenario.py now
writes, to test-results/grading/backfill/<batch>/<run>/trajectory.npz, plus backfill.json with the re-solve's
status next to the original's. Nothing in the run's own outputs changes. grade.py reads these files when a
run has no trajectory.npz of its own.

Usage:
  python rsi/grader/backfill_trajectories.py <batch> [RUN ...] [--jobs 3] [--force]
"""
import argparse, concurrent.futures, contextlib, io, json, os, pathlib, subprocess, sys, time, traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grade as G  # noqa: E402  (paths, final_run)
from _paths import WORKTREES  # noqa: E402  (importable once grade has set up sys.path)


def source_tree(batch, run):
    """The live worktree when it still exists (short paths), else the harvested copy."""
    wt = WORKTREES / f"{batch}-{run}"
    return wt if wt.is_dir() else G.run_tree(batch, run)


def backfill_one(batch, run):
    out_dir = G.BACKFILL / batch / run
    tree = source_tree(batch, run)
    scen, final, _ = G.final_run(tree)
    rec = {"batch": batch, "run": run, "tree": str(tree), "final_run": final.get("run") if final else None}
    if final is None:
        return rec | {"result": "no final run"}

    sys.path.insert(0, str(G.SKILL_CODE))
    import matplotlib; matplotlib.use("Agg")
    import run_scenario as rs
    import runtime_rpod.Optimization.SCP.run_generated_scp_code as rg

    run_dir = scen / "runs" / final["run"]
    files = rs.scenario_files(scen)
    params = json.loads((run_dir / "case_params.json").read_text(encoding="utf-8-sig"))
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        art = rg.auto_execute_class_from_file(str(files["scp"]), case_params=params)
    ctx = rs.build_ctx(art, params)
    rec |= {"solve_status": art["solve_status"], "report_solve_status": report.get("solve_status"),
            "seconds": round(time.time() - t0, 1)}
    rec["same_status"] = rec["solve_status"] == rec["report_solve_status"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if ctx is None:
        rec["result"] = "no trajectory"
    else:
        rs.save_trajectory(out_dir / rs.TRAJECTORY_FILE, art, ctx)
        rec["result"] = "written"
    (out_dir / "backfill.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def _child(batch, run):
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), batch, run, "--one"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode, tail, r.stderr[-1500:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("batch")
    ap.add_argument("runs", nargs="*", help="run ids (default: every run in the batch)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="redo runs that already have a backfill")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)  # in-process, one run (used by the driver)
    a = ap.parse_args()
    if a.one:
        try:
            print(json.dumps(backfill_one(a.batch, a.runs[0])))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            sys.exit(1)
        return
    runs = a.runs or sorted(d.name for d in (G.RAW / a.batch).iterdir() if d.is_dir())
    todo = [r for r in runs if a.force or not (G.BACKFILL / a.batch / r / "backfill.json").exists()]
    print(f"{len(todo)} run(s) to backfill ({len(runs) - len(todo)} already done), {a.jobs} at a time", flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(_child, a.batch, r): r for r in todo}
        for f in concurrent.futures.as_completed(futs):
            rc, tail, err = f.result()
            try:
                rec = json.loads(tail)
                msg = f"{rec['result']}  solve {rec.get('solve_status')} (report {rec.get('report_solve_status')})  {rec.get('seconds')} s"
            except (json.JSONDecodeError, KeyError):
                msg = tail
            print(f"{futs[f]}: {msg}" + (f"\n{err}" if rc else ""), flush=True)


if __name__ == "__main__":
    main()
