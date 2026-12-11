"""Checks that need no agent or solver. Usage: python rsi/loop/test_self_improvement.py"""
import pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "improver_gated"))
import edits as E  # noqa: E402
import gate as G  # noqa: E402
import leakage_audit as A  # noqa: E402
import report as R  # noqa: E402


def test_gate():
    # 6 prompts were failing and 6 were passing; the current version fixes 1 and breaks none.
    prev = {f"f{i}": "fail" for i in range(6)} | {f"p{i}": "pass" for i in range(6)}
    base = prev | {"f0": "pass"}
    breaks = prev | {"f0": "pass", "f1": "pass", "f2": "pass", "p0": "fail"} | {}
    breaks = {k: ("pass" if k.startswith("p") else v) for k, v in breaks.items()} | {"p0": "fail"}
    fixes = {k: "pass" for k in prev} | {f"f{i}": "fail" for i in range(3, 6)}
    useless = base
    winner, table = G.choose(prev, base, {"cand-1": breaks, "cand-2": fixes, "cand-3": useless})
    assert winner == "cand-2", table
    assert [(r["F"], r["R"], r["score"], r["accepted"]) for r in table] == [(3, 1, 1, False), (3, 0, 2, True), (1, 0, 0, False)]
    assert G.choose(prev, base, {"cand-3": useless})[0] is None
    assert G.counts({"a": "fail", "b": "pass"}, {"a": "pending", "b": "pending"}) == (0, 0)


def test_edits():
    skill = "# Skill\r\n\r\n## Handoff\r\nDo it.\r\n"
    one = E.apply_edit(skill, {"op": "ADD", "rule": "first rule"})
    assert E.rules_of(one) == [("r1", "first rule")] and "## Handoff\r\nDo it.\r\n" in one
    two = E.apply_edit(one, {"op": "ADD", "rule": "second\n rule"})
    assert E.rules_of(two) == [("r1", "first rule"), ("r2", "second rule")]
    mod = E.apply_edit(two, {"op": "MODIFY", "target": "r1", "rule": "better"})
    assert E.rules_of(mod)[0] == ("r1", "better")
    rem = E.apply_edit(mod, {"op": "REMOVE", "target": "r1"})
    assert E.rules_of(rem) == [("r2", "second rule")]
    assert E.rules_of(E.apply_edit(rem, {"op": "ADD", "rule": "third"}))[-1] == ("r3", "third")
    for bad in ({"op": "ADD"}, {"op": "MODIFY", "target": "r9", "rule": "x"}, {"op": "REMOVE", "target": "r9"}, {"op": "?"}):
        try:
            E.apply_edit(rem, bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    try:
        E.apply_edit(two, {"op": "ADD", "rule": "x"}, max_rules=2)
    except ValueError:
        return
    raise AssertionError("no cap")


def test_audit():
    prompts = ["stay at least 40 m away", "speed below 5 mm/s"]
    assert A.audit({"rule": "split a two-sided constraint into two windows"}, prompts) == []
    assert A.audit({"rule": "for P29 pick the +N side"}, prompts)
    assert A.audit({"rule": "use a sphere of 40 meters"}, prompts)
    assert A.audit({"rule": "use a sphere of 41 m"}, prompts) == []


def test_report_hides_what_it_must():
    row = {"outcome": "fail", "verdict": "fail", "checks": [
        {"name": "T08", "counted": True, "passed": False, "value": 0.0782, "limit": 0.01, "units": "mm/s", "worst_step": 37},
        {"name": "end_state", "counted": True, "passed": False, "value": 2.0, "limit": 0.01, "units": "m"},
        {"name": "scenario_keep_out", "counted": False, "passed": False, "value": 1.0, "units": "m"}]}
    lines = R.failed_checks(row)
    assert lines[0] == "T08 (delta-v budget): missed by 0.0782 mm/s" and len(lines) == 2
    text = " ".join(lines)
    assert "37" not in text and "0.01" not in text and "node" not in text


def test_report_shows_every_passing_run():
    row = {"batch": "none", "run": "P01", "verdict": "pass", "outcome": "pass", "checks": []}
    text = R.build([], [row], [dict(row, run="P02"), dict(row, run="P03")])
    assert "## Run 1" in text and "## Run 3" in text and "3 passing runs, 2 of them shown short" in text
    assert text.count("Agent's final message") == 1


def test_probe_stays_out_of_sample():
    import loop as L
    rows = [{"prompt": f"P{i:02d}", "verdict": "fail" if i in (1, 2, 30) else "pending" if i == 3 else "pass"} for i in range(1, 51)]
    batch = [f"P{i:02d}" for i in range(26, 51)]
    probe = L.select_probe(rows, batch, 8, 8, 0)
    assert not set(probe) & set(batch) and probe[:2] == ["P01", "P02"] and len(probe) == 10 and "P03" not in probe
    assert probe == L.select_probe(rows, batch, 8, 8, 0)
    assert len(L.select_probe(rows, batch, 1, 8, 0)) == 9  # at most n_failing failures
    assert L.select_probe(rows, batch, 8, 8, "1:probe:0:1") != L.select_probe(rows, batch, 8, 8, "1:probe:0:2")
    one_failure = [r for r in rows if r["prompt"] != "P02"]  # P30 is in the batch: only P01 is left, and that is enough
    assert [p for p in L.select_probe(one_failure, batch, 8, 8, 0) if p in ("P01", "P02", "P30")] == ["P01"]


def test_resume_keeps_finished_probes_only():
    import json, tempfile, loop as L
    saved = L.REPO, L.GRADING, L.run_batch, L.grade, L.cleanup
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        L.REPO, L.GRADING = tmp, tmp / "grading"
        ran = []
        L.run_batch = lambda commit, prompts, batch, folder: ran.append(batch)
        L.grade = lambda batch: [{"prompt": "P1", "verdict": "fail"}]
        L.cleanup = lambda batch: None
        try:
            for batch, runs in (("done", ["P1", "P2"]), ("cut", ["P1"])):  # "cut" was stopped before P2 finished
                for run in runs:
                    folder = tmp / "test-results" / "rpod-batch" / batch / run
                    folder.mkdir(parents=True)
                    (folder / "status.txt").write_text("exit_code=0")
                (tmp / "grading" / batch).mkdir(parents=True)
                (tmp / "grading" / batch / "graded.json").write_text(json.dumps({"runs": [{"prompt": "P1", "verdict": "pass"}]}))
            prompts = [{"id": "P1"}, {"id": "P2"}]
            assert L.probe_verdicts("c", prompts, "done", tmp, reuse=True) == {"P1": "pass"} and ran == []
            assert L.probe_verdicts("c", prompts, "cut", tmp, reuse=True) == {"P1": "fail"} and ran == ["cut"]
            assert L.probe_verdicts("c", prompts, "done", tmp) == {"P1": "fail"} and ran == ["cut", "done"]
        finally:
            L.REPO, L.GRADING, L.run_batch, L.grade, L.cleanup = saved


def test_train_passes_history_and_skill_from_step_to_step():
    import argparse, json, tempfile, loop as L
    saved = L.OUT, L.step, L.batch_rows, L.git, L.graded_rows
    calls, branches, runs = [], {}, []

    def fake_step(a, history=None, draw=None):
        calls.append({"ref": a.ref, "batch": a.batch_prompts.split(","), "history": [r["prompt"] for r in history], "draw": draw})
        return {"branch_now": f"commit-{a.step}", "failed": [], "probe": []}

    def fake_rows(commit, prompts, batch, folder, reuse=False):
        runs.append((commit, batch))
        return [{"verdict": "pass" if batch != "si-x-val-1" else "fail"} for _ in prompts]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        graded = tmp / "start.json"
        graded.write_text(json.dumps({"runs": [{"prompt": f"P{i:02d}", "verdict": "pass"} for i in range(1, 51)]}))
        L.OUT, L.step, L.graded_rows = tmp, fake_step, fake_rows
        L.batch_rows = lambda tag: [{"prompt": p, "verdict": "pass"} for p in calls[-1]["batch"]]
        L.git = lambda *args: branches.update({args[-2]: args[-1]}) or b""
        try:
            a = argparse.Namespace(arm="x", ref="start", graded=str(graded), procedure="p", resume=False, epochs=2, batch_size=15,
                                   val_prompts="P01,P02", test_prompts="P03,P04,P05", eval_prompts=None)
            log = L.train(a)
        finally:
            L.OUT, L.step, L.batch_rows, L.git, L.graded_rows = saved
    held = {"P01", "P02", "P03", "P04", "P05"}
    assert len(calls) == 6 and all(not held & set(c["batch"]) and not held & set(c["history"]) for c in calls)
    assert sorted(calls[0]["batch"] + calls[1]["batch"] + calls[2]["batch"]) == sorted(f"P{i:02d}" for i in range(6, 51))
    assert calls[0]["ref"] == "start" and calls[1]["ref"] == "commit-1" and calls[3]["ref"] == "commit-3"
    assert calls[1]["history"] == calls[0]["batch"]  # the earlier batch only
    assert sorted(calls[2]["history"]) == sorted(calls[0]["batch"] + calls[1]["batch"])
    assert sorted(calls[3]["history"]) == sorted(calls[0]["batch"] + calls[1]["batch"] + calls[2]["batch"])  # previous epoch
    assert len({c["draw"] for c in calls}) == 6 and calls[0]["batch"] != calls[3]["batch"]
    assert log["best"] == "start" and branches["si/x-best"] == "start"  # ties go to the earlier version
    assert runs[-1] == ("start", "si-x-test") and log["test_passes"] == 3


def test_train_takes_validation_and_test_from_another_file():
    import argparse, json, tempfile, loop as L
    saved = L.OUT, L.step, L.batch_rows, L.git, L.graded_rows
    batches, scored = [], {}

    def fake_step(a, history=None, draw=None):
        batches.extend(a.batch_prompts.split(","))
        return {"branch_now": "c", "failed": [], "probe": []}

    def fake_rows(commit, prompts, batch, folder, reuse=False):
        scored[batch] = [p["id"] for p in prompts]
        return [{"verdict": "pass"} for _ in prompts]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        graded, extra = tmp / "start.json", tmp / "extra.json"
        graded.write_text(json.dumps({"runs": [{"prompt": f"P{i:02d}", "verdict": "pass"} for i in range(1, 51)]}))
        extra.write_text(json.dumps([{"id": "E01", "prompt": "a"}, {"id": "E02", "prompt": "b"}]))
        L.OUT, L.step, L.graded_rows, L.git = tmp, fake_step, fake_rows, lambda *args: b""
        L.batch_rows = lambda tag: []
        try:
            L.train(argparse.Namespace(arm="x", ref="s", graded=str(graded), procedure="p", resume=False, epochs=1, batch_size=50,
                                       val_prompts="E01", test_prompts="E02", eval_prompts=str(extra)))
        finally:
            L.OUT, L.step, L.batch_rows, L.git, L.graded_rows = saved
    assert len(batches) == 50 and "E01" not in batches and "E02" not in batches
    assert scored["si-x-val-0"] == ["E01"] and scored["si-x-test"] == ["E02"]


def test_step_without_failures_calls_no_improver():
    import argparse, json, tempfile, loop as L
    saved = L.OUT, L.git, L.I.prepare, L.R.build

    def must_not_run(*args):
        raise AssertionError("improver called")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        graded = tmp / "graded.json"
        graded.write_text(json.dumps({"runs": [{"prompt": f"P{i:02d}", "verdict": "pass"} for i in range(1, 51)]}))
        L.OUT, L.git, L.I.prepare, L.R.build = tmp, lambda *args: b"commit", must_not_run, lambda failed, passing, short: ""
        try:
            a = argparse.Namespace(arm="x", step=1, ref="r", graded=str(graded), run_batch=False, batch_prompts="P26,P27",
                                   probe_prompts=None, procedure="p", dry_run=False, resume=False)
            assert L.step(a)["skipped"] == "no failure in the batch"
        finally:
            L.OUT, L.git, L.I.prepare, L.R.build = saved


def test_step_without_gate_applies_the_first_candidate_and_runs_no_probe():
    import argparse, json, tempfile, loop as L
    saved = L.OUT, L.git, L.I.prepare, L.I.run, L.R.build, L.commit_skill, L.probe_verdicts
    moved = []

    def no_probe(*args, **kw):
        raise AssertionError("probe run")

    def fake_git(*args):
        if args[:2] == ("branch", "-f"):
            moved.append(args[-1])
        return b"cand-commit-1" if args[0] == "rev-parse" else b"skill text"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        graded = tmp / "graded.json"
        graded.write_text(json.dumps({"runs": [{"prompt": "P26", "verdict": "fail"}, {"prompt": "P27", "verdict": "pass"}]}))
        work = tmp / "work"
        work.mkdir()
        (work / "candidates.json").write_text("[]")
        edits = [{"op": "ADD", "mechanism": "m1", "rule": "first rule"}, {"op": "ADD", "mechanism": "m2", "rule": "second rule"}]
        L.OUT, L.git, L.I.prepare, L.I.run, L.R.build = tmp, fake_git, lambda *args: work, lambda w, k: edits, lambda f, p, s: ""
        L.commit_skill, L.probe_verdicts = (lambda ref, text, msg: f"cand-commit-{1 + ('second rule' in text)}"), no_probe
        try:
            a = argparse.Namespace(arm="x", step=1, ref="r", graded=str(graded), run_batch=False, batch_prompts="P26,P27",
                                   probe_prompts=None, procedure=str(HERE / "improver_gated"), dry_run=False, resume=False, no_gate=True)
            log = L.step(a)
        finally:
            L.OUT, L.git, L.I.prepare, L.I.run, L.R.build, L.commit_skill, L.probe_verdicts = saved
    assert log["winner"] == "cand-1" and log["gate"] is None and log["probe"] == [] and moved == ["cand-commit-1"]


def test_report_shows_the_agents_failure_reason():
    import report as R
    assert R.failure_reason("text\n**Failure reason:** the cone axis is reversed.") == "the cone axis is reversed."
    assert R.failure_reason("no such line") is None


def test_candidate_commit_changes_only_skill_md():
    import edits as E2, loop as L
    head = L.git("rev-parse", "HEAD").decode().strip()
    new = E2.apply_edit(L.git("show", f"{head}:{L.SKILL_MD}").decode("utf-8"), {"op": "ADD", "rule": "test rule"})
    L.OUT.mkdir(parents=True, exist_ok=True)
    commit = L.commit_skill(head, new, "test")
    assert L.git("diff", "--name-only", head, commit).decode().split() == [L.SKILL_MD]
    assert E2.rules_of(L.git("show", f"{commit}:{L.SKILL_MD}").decode("utf-8")) == [("r1", "test rule")]


def test_improver_settings():
    import run_improver as I
    assert I.MODEL == __import__("os").environ.get("IMPROVER_MODEL", "sonnet")
    assert "{k}" in I.FRAME and "independent" in I.FRAME


def test_rule_memory_history():
    import rule_memory as M
    row = lambda p, v: {"prompt": p, "verdict": v}
    start = [row("A", "pass"), row("B", "fail"), row("C", "pass")]
    steps = [
        {"step": 1, "rows": [row("A", "pass"), row("B", "fail")], "edit": {"op": "ADD", "mechanism": "m1", "rule": "x"}},
        {"step": 2, "rows": [row("C", "fail"), row("B", "pass")], "edit": {"op": "ADD", "mechanism": "m2", "rule": "y"}},
        {"step": 3, "rows": [row("A", "fail")], "edit": {"op": "MODIFY", "target": "r1", "mechanism": "m3", "rule": "z"}},
        {"step": 4, "rows": [row("C", "pass")], "edit": {"op": "REMOVE", "target": "r2", "mechanism": "harm"}},
        {"step": 5, "rows": [row("B", "fail")], "edit": None}]
    rules, removed, last = M.walk(start, steps)
    assert list(rules) == ["r1"] and rules["r1"]["changes"] == [(3, "m3")]
    assert removed[0]["id"] == "r2" and removed[0]["removed"] == 4
    assert last["B"] == ("fail", 5)
    assert M.earlier_verdicts(start, steps)["B"] == "pass (step 2)"
    assert M.earlier_verdicts(start, steps[:1])["A"] == "pass (starting skill)"
    text = M.render(start, steps)
    assert 'r1: added at step 1 for "m1". Changed at step 3 for "m3".' in text and "1 of 10 rules" in text
    assert "removed at step 4" in text


def test_report_shows_the_previous_verdict_only_with_memory():
    row = {"batch": "none", "run": "P01", "prompt": "P01", "verdict": "fail", "outcome": "fail", "checks": []}
    assert "previous run: pass (step 2)" in R.build([row], [], earlier={"P01": "pass (step 2)"})
    assert "previous run" not in R.build([row], [])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
