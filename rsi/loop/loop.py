"""One step of the improvement loop (approach B). Each stage is its own function and can be replaced.

  python rsi/loop/loop.py --arm B-s1 --step 1 --ref <commit> --graded <graded.json> [--dry-run]

--graded is the graded batch the improver learns from (or give --run-batch to run it first). The step then: writes
the report, calls the improver, audits and commits each edit as a candidate, runs the current version and each
candidate on the probe, grades them, applies the gate, and moves branch si/<arm> to the winner. --dry-run stops
before calling the improver, and prints the report's size and the probe. --resume continues an interrupted step with
the same arguments: it keeps the report and the candidates in step.json, and runs only the probes not yet finished.

The probe is out of sample, as in GRASP: only prompts outside the batch the improver learned from. --batch-prompts and
--probe-prompts choose them by hand, which can break this rule. A step with no failure in its batch, or no probe, calls
no improver and leaves the skill as it is.

Several steps, as in GRASP (see train()):

  python rsi/loop/loop.py --train --arm B-s0 --ref <commit> --graded <graded.json> --epochs 2 --batch-size 25 [--val-prompts P01,P02] [--test-prompts P03,P04] [--eval-prompts <file>] [--resume]

--graded holds the verdicts of the skill at --ref, which start the history (or give --run-batch to run them first).
--no-gate applies the improver's first candidate at every step, with no probe and no gate (and no starting history).
--start-arm reuses another arm's validation batch of the starting skill instead of running it again.
--memory shows the improver the history of each learned rule (rules.md, see rule_memory.py) and, in the report, each
prompt's verdict at its previous run. It needs the starting skill's verdicts on the training prompts: those of
--graded, of --start-arm's initial batch, or a batch it runs first.
--resume skips the finished steps and continues the interrupted one. --eval-prompts is a prompts file for validation and
test prompts that are not among the training prompts; they need a mapping in prompt_constraints.json for the judge.
TRAIN_PROMPTS replaces the training prompts file (default prompts_campaign50.json); FEAS_MAPPING gives the judge a mapping
that covers all the prompts used.

Settings (environment, as in scripts/run-rpod-batch.sh): EXECUTOR_MODEL (haiku), K (2), PROBE_FAILING (8),
PROBE_PASSING (8), SAMPLE_PASSING (3, passing runs shown in full in the report; the others are short), CONCURRENCY (5), SEED (0). The improver: see
run_improver.py.
Written to test-results/self_improvement/<arm>/step-<n>/. Procedure folder: improver/, or --procedure for approach C.
"""
import argparse, importlib.util, json, os, pathlib, random, re, shutil, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import edits as E  # noqa: E402
import leakage_audit as A  # noqa: E402
import report as R  # noqa: E402
import rsi_overview as O  # noqa: E402
import rule_memory as M  # noqa: E402
import run_improver as I  # noqa: E402
import quota_retry as Q  # noqa: E402

CFG = {"model": os.environ.get("EXECUTOR_MODEL", "haiku"), "k": int(os.environ.get("K", 2)),
       "probe_failing": int(os.environ.get("PROBE_FAILING", 8)), "probe_passing": int(os.environ.get("PROBE_PASSING", 8)),
       "sample_passing": int(os.environ.get("SAMPLE_PASSING", 3)),
       "concurrency": os.environ.get("CONCURRENCY", "5"), "seed": int(os.environ.get("SEED", 0))}
PROMPTS = pathlib.Path(os.environ.get("TRAIN_PROMPTS", REPO / "rsi" / "requests" / "prompts_campaign50.json"))
OUT = REPO / "test-results" / "self_improvement"
GRADING = REPO / "test-results" / "grading"
SKILL_MD = I.SKILL + "/SKILL.md"
GIT_BASH = pathlib.Path("C:/Program Files/Git/bin/bash.exe")  # plain "bash" can be WSL's on Windows
BASH = os.environ.get("BASH_EXE", str(GIT_BASH) if GIT_BASH.exists() else "bash")


def refresh_page():
    """Rebuild the overview pages, unless OUT points elsewhere (the tests)."""
    if OUT == REPO / "test-results" / "self_improvement":
        try:
            O.refresh()
        except Exception as e:  # on the cluster other jobs write the same folder; the page is not worth a stop
            print(f"overview page not refreshed: {e}", flush=True)


def git(*args, input=None, env=None):
    done = subprocess.run(["git", "-C", str(REPO), *args], input=input, env=env, capture_output=True, check=True)
    return done.stdout


# ------------------------------------------------------------------ the batch and the judge
def run_batch(ref, prompts, batch_id, folder):
    """Run the executor on these prompts at this ref, with the batch script as it is."""
    file = folder / f"{batch_id}.prompts.json"
    file.write_text(json.dumps(prompts), encoding="utf-8")
    env = dict(os.environ, MODEL=CFG["model"], BASE_BRANCH=ref, BATCH_ID=batch_id, PROMPTS_FILE=file.as_posix(),
               CONCURRENCY=CFG["concurrency"])
    with open(folder / f"{batch_id}.log", "w", encoding="utf-8") as log:
        done = subprocess.run([BASH, "scripts/run-rpod-batch.sh"], cwd=REPO, env=env, stdout=log, stderr=log)
    raw = REPO / "test-results" / "rpod-batch" / batch_id
    early_quota = done.returncode == 1 and re.search(
        r"^Codex usage limit reached in \S+; not starting more runs\.$",
        (folder / f"{batch_id}.log").read_text(encoding="utf-8", errors="replace"), re.M)
    complete = len(list(raw.glob("*/status.txt"))) == len(prompts)
    if Q.enabled() and (early_quota or done.returncode == 0 and complete):
        messages = Q.batch_quota(raw)
        if messages:
            raise Q.QuotaExceeded(messages)
    done.check_returncode()
    status = [f.read_text(encoding="utf-8", errors="replace") for f in (REPO / "test-results" / "rpod-batch" / batch_id).glob("*/status.txt")]
    errors = sum("is_error=True" in t for t in status)
    if errors * 2 > len(prompts):  # for example, a usage limit: stop instead of grading empty runs as failures
        raise SystemExit(f"{batch_id}: {errors} of {len(prompts)} runs ended with an error; stopping")
    unreachable = api_errors(batch_id)
    if unreachable:  # a lost connection is not the agent's failure: stop, and --resume runs the batch again
        raise SystemExit(f"{batch_id}: {unreachable} runs ended in an error (connection, usage limit or crash); stopping (--resume runs it again)")
    check_model(batch_id)


def errored_runs(batch_id):
    """The runs of this batch that ended in an error instead of finishing: a lost connection (api_error), a usage limit
    (Codex reports it as a plain error), a crash. Their verdict says nothing about the skill, so they are never graded
    as failures: the batch stops and runs again."""
    return {f.parent.name for f in (REPO / "test-results" / "rpod-batch" / batch_id).glob("*/status.txt")
            if "is_error=True" in f.read_text(encoding="utf-8", errors="replace")}


def api_errors(batch_id):
    """How many runs of this batch ended in an error (see errored_runs)."""
    return len(errored_runs(batch_id))


def check_model(batch_id):
    """Stop if a Claude run used another model than the one asked for. A user's own settings or environment can
    remap a model name (seen with Haiku 4.5 and Fable instead of the requested models). Checked only for full model
    ids (claude-...), which the run's log records as given; aliases such as 'haiku' resolve to a dated id."""
    want = CFG["model"]
    if not want.startswith("claude-"):
        return
    wrong = []
    for log in (REPO / "test-results" / "rpod-batch" / batch_id).glob("*/actions.log"):
        m = re.search(r"# session start  model=(\S+)", log.read_text(encoding="utf-8", errors="replace"))
        if m and m.group(1) != want:
            wrong.append(f"{log.parent.name}: {m.group(1)}")
    if wrong:
        raise SystemExit(f"{batch_id}: runs used another model than {want}: {', '.join(wrong)}; stopping")


def grade(batch_id):
    subprocess.run([sys.executable, "rsi/grader/grade.py", batch_id], cwd=REPO, capture_output=True, check=True)
    return json.loads((GRADING / batch_id / "graded.json").read_text(encoding="utf-8"))["runs"]


def cleanup(batch_id):
    """Remove a finished batch's worktrees and branches; its results stay in test-results/."""
    with I.iso.worktree_guard(I.WORKTREES, exclusive=True):
        _cleanup_unlocked(batch_id)


def _cleanup_unlocked(batch_id):
    """Caller must hold the lifecycle lock on Linux."""
    base = I.WORKTREES.resolve()
    def remove_residue(path):
        path = pathlib.Path(path)
        if path.resolve().parent != base or not path.name.startswith(f"{batch_id}-"):
            raise ValueError(f"Refusing to remove path outside this batch: {path}")
        if path.exists():
            shutil.rmtree(path)
    for line in git("worktree", "list", "--porcelain").decode().splitlines():
        if line.startswith("worktree ") and f"/{batch_id}-" in line:
            path = line.split(" ", 1)[1]
            try:
                git("worktree", "remove", "--force", path)
            except subprocess.CalledProcessError:
                # On Windows Git may unregister a worktree but leave generated files behind.
                if f"worktree {path}" in git("worktree", "list", "--porcelain").decode().splitlines():
                    raise
            remove_residue(path)
    # A previous interrupted cleanup can leave an unregistered directory.
    if base.exists():
        for path in base.iterdir():
            if path.is_dir() and path.name.startswith(f"{batch_id}-"):
                remove_residue(path)
    names = git("for-each-ref", "--format=%(refname:short)", f"refs/heads/test/rpod-{batch_id}-*").decode().split()
    if names:
        git("branch", "-q", "-D", *names)


def batch_is_complete(batch_id, prompt_ids):
    return all((REPO / "test-results" / "rpod-batch" / batch_id / p / "status.txt").exists() for p in prompt_ids)


def verdicts(rows):
    return {r["prompt"]: r["verdict"] for r in rows}


def graded_rows(commit, prompts, batch, folder, reuse=False):
    """Run and grade these prompts at this commit. With reuse, a finished and graded batch keeps its rows and is not graded
    again: grade.py reads the final run from the worktree, which cleanup removes, so it would find no trajectory."""
    graded = GRADING / batch / "graded.json"
    if reuse and graded.exists() and batch_is_complete(batch, [p["id"] for p in prompts]) and not api_errors(batch):
        return json.loads(graded.read_text(encoding="utf-8"))["runs"]
    waiter = Q.Waiter(folder / f"{batch}.quota-wait.json", CFG["model"])
    while True:
        cleanup(batch)
        shutil.rmtree(REPO / "test-results" / "rpod-batch" / batch, ignore_errors=True)
        try:
            run_batch(commit, prompts, batch, folder)
            break
        except Q.QuotaExceeded as failure:
            # Keep raw results/worktrees throughout the wait; existing cleanup only
            # runs when the retry actually starts. Never grade a quota-failed batch.
            waiter.wait(failure)
    rows = grade(batch)
    cleanup(batch)
    return rows


def probe_verdicts(commit, prompts, batch, folder, reuse=False):
    """One version's verdicts on the probe."""
    return verdicts(graded_rows(commit, prompts, batch, folder, reuse))


# ------------------------------------------------------------------ the probe
def select_probe(history, exclude, n_failing, n_passing, seed):
    """Up to n_failing earlier failures and n_passing passing prompts, leaving out the batch the edits came from. With
    fewer failures it takes those there are, even only one."""
    fails = sorted(r["prompt"] for r in history if r["verdict"] == "fail" and r["prompt"] not in exclude)
    passes = sorted(r["prompt"] for r in history if r["verdict"] == "pass" and r["prompt"] not in exclude)
    random.Random(f"{seed}:failing").shuffle(fails)
    random.Random(seed).shuffle(passes)
    return sorted(fails[:n_failing]) + sorted(passes[:n_passing])


# ------------------------------------------------------------------ candidates as commits
def commit_skill(ref, text, message):
    """A commit on top of ref with this SKILL.md, made without touching any working folder."""
    blob = git("hash-object", "-w", "--no-filters", "--stdin", input=text.encode("utf-8")).decode().strip()
    index = OUT / f".index-{os.getpid()}"
    env = dict(os.environ, GIT_INDEX_FILE=str(index))
    try:
        git("read-tree", ref, env=env)
        git("update-index", "--add", "--cacheinfo", f"100644,{blob},{SKILL_MD}", env=env)
        tree = git("write-tree", env=env).decode().strip()
    finally:
        index.unlink(missing_ok=True)
    return git("commit-tree", tree, "-p", ref, "-m", message).decode().strip()


def load_gate(procedure):
    spec = importlib.util.spec_from_file_location("gate", pathlib.Path(procedure) / "gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def skill_size(commit):
    """Length of the skill at this commit, tracked per step."""
    text = git("show", f"{commit}:{SKILL_MD}").decode("utf-8")
    return {"skill_chars": len(text), "learned_rules": len(E.rules_of(text))}


# ------------------------------------------------------------------ one step
def step(a, history=None, draw=None, memory=None):
    """One step. history: the graded rows the probe draws from (default: the rows of this step's batch or --graded).
    draw: what seeds the random choices of this step (default: SEED). memory: with --train --memory, the starting
    verdicts and the earlier steps, as rule_memory.walk() takes them."""
    draw = CFG["seed"] if draw is None else draw
    folder = OUT / a.arm / f"step-{a.step}"
    folder.mkdir(parents=True, exist_ok=True)
    all_prompts = {p["id"]: p for p in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    batch_ids = a.batch_prompts.split(",") if a.batch_prompts else list(all_prompts)
    tag = f"si-{a.arm}-{a.step}"
    log = {"arm": a.arm, "step": a.step, "ref": a.ref, "config": CFG, "improver_model": I.MODEL}
    old = None
    if a.resume and (folder / "step.json").exists():
        old = json.loads((folder / "step.json").read_text(encoding="utf-8"))
    resume_candidates = bool(old and "edits" in old)

    if a.run_batch:
        rows = graded_rows(a.ref, [all_prompts[p] for p in batch_ids], f"{tag}-batch", folder, reuse=a.resume)
    else:
        rows = json.loads(pathlib.Path(a.graded).read_text(encoding="utf-8"))["runs"]
    in_batch = [r for r in rows if r["prompt"] in batch_ids]
    failed = [r for r in in_batch if r["verdict"] == "fail"]
    passing = [r for r in in_batch if r["verdict"] == "pass"]
    random.Random(draw).shuffle(passing)
    extra, earlier = {}, None
    if memory is not None:
        steps = memory["steps"] + [{"step": a.step, "rows": in_batch, "edit": None}]
        earlier = M.earlier_verdicts(memory["start"], steps)
        extra = {"rules.md": M.render(memory["start"], steps)}
        (folder / "rules.md").write_text(extra["rules.md"], encoding="utf-8")
    if resume_candidates:
        report_text = (folder / "report.md").read_text(encoding="utf-8")
    else:
        report_text = R.build(failed, passing[:CFG["sample_passing"]], passing[CFG["sample_passing"]:],
                              **({"earlier": earlier} if earlier else {}))
        (folder / "report.md").write_text(report_text, encoding="utf-8")

    no_gate = getattr(a, "no_gate", False)
    pool = rows if history is None else history
    if no_gate:  # the first candidate is applied as it is: no probe, no gate
        probe, previous = [], {}
    else:
        probe = a.probe_prompts.split(",") if a.probe_prompts else select_probe(pool, batch_ids, CFG["probe_failing"], CFG["probe_passing"], draw)
        previous = {p: v for p, v in verdicts(pool).items() if p in probe}
    if set(probe) - set(previous):
        raise SystemExit(f"no earlier verdict for probe prompts {sorted(set(probe) - set(previous))}: the gate cannot use them")
    log |= {"batch_prompts": batch_ids, "failed": [r["prompt"] for r in failed], "probe": probe, "previous": previous}
    print(f"batch {len(in_batch)} prompts, {len(failed)} failed: {log['failed']}")
    print(f"probe {len(probe)}: {probe}, earlier failures in it: {sum(v == 'fail' for v in previous.values())}")
    print(f"report.md: {len(report_text)} characters. Improver: {I.MODEL}, K = {CFG['k']}.")
    if old and any(old[k] != log[k] for k in ("ref", "batch_prompts", "failed", "probe", "previous")):
        raise SystemExit("--resume: these arguments do not match the step.json of the interrupted step")
    if a.dry_run:
        if not a.resume:
            (folder / "step.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        return log

    if not failed or (not probe and not no_gate):
        log["skipped"] = "no failure in the batch" if not failed else "no probe prompt outside the batch"
        git("branch", "-f", f"si/{a.arm}", a.ref)
        log["branch_now"] = git("rev-parse", f"si/{a.arm}").decode().strip()
        log |= skill_size(log["branch_now"])
        (folder / "step.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(f"Skipped, no improver call: {log['skipped']}. si/{a.arm} at {log['branch_now'][:7]}.")
        return log

    if resume_candidates:
        log["edits"] = old["edits"]
        candidates = {f"cand-{i}": e["commit"] for i, e in enumerate(old["edits"], 1) if e.get("commit")}
        print(f"Resuming with {len(candidates)} candidates from step.json.")
    else:
        work = I.prepare(f"{a.arm}-step-{a.step}", a.ref, a.procedure, report_text, **({"extra": extra} if extra else {}))
        proposed = I.run(work, CFG["k"])
        shutil.copy(work / "candidates.json", folder / "candidates.json")
        skill_text = git("show", f"{a.ref}:{SKILL_MD}").decode("utf-8")
        train_texts = [p["prompt"] for p in all_prompts.values()]
        candidates, log["edits"] = {}, []
        for i, edit in enumerate(proposed, 1):
            entry = {"edit": edit, "rejected": A.audit(edit, train_texts)}
            if not entry["rejected"]:
                try:
                    new_text = E.apply_edit(skill_text, edit)
                    candidates[f"cand-{i}"] = commit_skill(a.ref, new_text, f"Skill candidate: {edit.get('mechanism', '')}"[:72])
                except ValueError as e:
                    entry["rejected"] = [str(e)]
            entry["commit"] = candidates.get(f"cand-{i}")
            log["edits"].append(entry)
        (folder / "step.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(f"{len(proposed)} edits proposed, {len(candidates)} after the audit.")

    winner = None
    if no_gate:
        winner = next(iter(candidates), None)  # cand-1, or the first one that passed the audit
        log |= {"no_gate": True, "gate": None, "winner": winner}
    elif candidates and probe:
        gate = load_gate(a.procedure)
        probe_prompts = [all_prompts[p] for p in probe]
        results = {name: probe_verdicts(commit, probe_prompts, f"{tag}-{name}", folder, reuse=resume_candidates)
                   for name, commit in {"current": a.ref, **candidates}.items()}
        log["probe_baseline"] = results["current"]
        winner, table = gate.choose(previous, results.pop("current"), results)
        log |= {"probe_results": results, "gate": table, "winner": winner}
    if winner:
        git("branch", "-f", f"si/{a.arm}", candidates[winner])
    else:
        git("branch", "-f", f"si/{a.arm}", a.ref)
    log["branch_now"] = git("rev-parse", f"si/{a.arm}").decode().strip()
    log |= skill_size(log["branch_now"])
    (folder / "step.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"winner: {winner}. si/{a.arm} at {log['branch_now'][:7]}. Log: {folder / 'step.json'}")
    return log


# ------------------------------------------------------------------ several steps
def applied_edit(state):
    """The edit a finished step put into the skill, or None."""
    w = state.get("winner")
    return state["edits"][int(w.split("-")[1]) - 1]["edit"] if w else None


def batch_rows(tag):
    return json.loads((GRADING / f"{tag}-batch" / "graded.json").read_text(encoding="utf-8"))["runs"]


def passes(commit, prompts, batch, folder, reuse):
    return sum(r["verdict"] == "pass" for r in graded_rows(commit, prompts, batch, folder, reuse))


def train(a):
    """Epochs of steps, as in GRASP. Each epoch shuffles the training prompts into batches, and each step starts from the
    skill the previous one left. A probe draws from the earlier batches of the epoch or, for the first batch, from the
    previous epoch; for the first epoch, from the verdicts of the starting skill. Validation and test prompts never reach
    the improver or a probe: the skill is scored on validation at the start and after each epoch, the best version
    (si/<arm>-best) wins, with ties to the earlier one, and it alone is scored on test."""
    folder = OUT / a.arm
    folder.mkdir(parents=True, exist_ok=True)
    a.no_gate, a.start_arm, a.memory = getattr(a, "no_gate", False), getattr(a, "start_arm", None), getattr(a, "memory", False)
    all_prompts = {p["id"]: p for p in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    val = a.val_prompts.split(",") if a.val_prompts else []
    test = a.test_prompts.split(",") if a.test_prompts else []
    train_ids = [p for p in all_prompts if p not in val + test]
    if len(train_ids) % a.batch_size:
        raise SystemExit(f"{len(train_ids)} training prompts do not split into equal batches of {a.batch_size}; choose a batch size that divides them")
    extra = json.loads(pathlib.Path(a.eval_prompts).read_text(encoding="utf-8")) if a.eval_prompts else []
    known = all_prompts | {p["id"]: p for p in extra}
    chosen = lambda ids: [known[p] for p in ids]
    initial = GRADING / f"si-{a.start_arm}-initial" / "graded.json"
    if a.graded:
        start = json.loads(pathlib.Path(a.graded).read_text(encoding="utf-8"))["runs"]
    elif a.memory and a.start_arm and initial.exists():  # read only, as for its validation batch
        start = json.loads(initial.read_text(encoding="utf-8"))["runs"]
    elif a.no_gate and not a.memory:  # the starting verdicts only feed the probe
        start = []
    else:
        start = graded_rows(a.ref, chosen(train_ids), f"si-{a.arm}-initial", folder, reuse=a.resume)
    earlier_epoch = [r for r in start if r["prompt"] in train_ids]
    code = git("rev-parse", "HEAD").decode().strip()
    dirty = bool(git("status", "--porcelain", "--", "rsi/loop", "scripts").strip())
    log = {"arm": a.arm, "ref": a.ref, "config": CFG, "epochs": a.epochs, "batch_size": a.batch_size, "train": train_ids,
           "validation": val, "test": test, "steps": [], "validation_scores": [],
           "loop": {"gate": not a.no_gate, "k": CFG["k"], "memory": a.memory,
                    "procedure": pathlib.Path(a.procedure).name, "failure_reason": os.environ.get("FAILURE_REASON") == "1",
                    "code_commit": code + ("+local changes" if dirty else "")}}
    save = lambda: (folder / "train.json").write_text(json.dumps(log, indent=1), encoding="utf-8")

    ref, n = a.ref, 0
    best_score, best_ref = None, a.ref
    if val and a.start_arm and not (GRADING / f"si-{a.start_arm}-val-start" / "graded.json").exists():
        raise SystemExit(f"--start-arm {a.start_arm}: its validation batch si-{a.start_arm}-val-start was never graded")
    if val:
        # --start-arm: the starting skill's validation batch of another arm (same skill, model and prompts), reused
        if a.start_arm:  # read only: never run or clean another arm's batch
            rows = json.loads((GRADING / f"si-{a.start_arm}-val-start" / "graded.json").read_text(encoding="utf-8"))["runs"]
            best_score = sum(r["verdict"] == "pass" for r in rows if r["prompt"] in val)
        else:
            best_score = passes(a.ref, chosen(val), f"si-{a.arm}-val-start", folder, a.resume)
        log["validation_scores"].append({"after": "start", "commit": a.ref, "passes": best_score})
    done = []  # with --memory: each finished step's batch and applied edit, for rule_memory
    for epoch in range(a.epochs):
        ids = list(train_ids)
        random.Random(f"{CFG['seed']}:shuffle:{epoch}").shuffle(ids)
        this_epoch = []
        for b in range(0, len(ids), a.batch_size):
            n += 1
            batch = ids[b:b + a.batch_size]
            path = folder / f"step-{n}" / "step.json"
            state = json.loads(path.read_text(encoding="utf-8")) if a.resume and path.exists() else None
            if state and "branch_now" in state:
                print(f"Step {n} already finished.")
            else:
                args = argparse.Namespace(arm=a.arm, step=n, ref=ref, graded=None, run_batch=True, batch_prompts=",".join(batch),
                                          probe_prompts=None, procedure=a.procedure, dry_run=False, resume=a.resume,
                                          no_gate=a.no_gate)
                mem = {"memory": {"start": [r for r in start if r["prompt"] in train_ids], "steps": done}} if a.memory else {}
                state = step(args, history=this_epoch or earlier_epoch,
                             draw=f"{CFG['seed']}:probe:{epoch}:{b // a.batch_size}", **mem)
            ref = state["branch_now"]
            this_epoch += batch_rows(f"si-{a.arm}-{n}")
            done.append({"step": n, "rows": batch_rows(f"si-{a.arm}-{n}"), "edit": applied_edit(state)})
            log["steps"].append({"step": n, "epoch": epoch, "batch": batch, "failed": state["failed"], "probe": state["probe"],
                                 "skipped": state.get("skipped"), "winner": state.get("winner"), "commit": ref,
                                 "skill_chars": state.get("skill_chars"), "learned_rules": state.get("learned_rules")})
            save()
            refresh_page()
        earlier_epoch = this_epoch
        if val:
            score = passes(ref, chosen(val), f"si-{a.arm}-val-{epoch}", folder, a.resume)
            log["validation_scores"].append({"after": epoch, "commit": ref, "passes": score})
            if score > best_score:
                best_score, best_ref = score, ref
            save()
    if not val:
        best_ref = ref
    git("branch", "-f", f"si/{a.arm}-best", best_ref)
    log["best"] = best_ref
    if test:
        log["test_passes"] = passes(best_ref, chosen(test), f"si-{a.arm}-test", folder, a.resume)
    save()
    refresh_page()
    print(f"Best: {best_ref[:7]}, on si/{a.arm}-best. Log: {folder / 'train.json'}")
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--step", type=int, help="the step's number; not with --train")
    ap.add_argument("--train", action="store_true", help="run several steps, with --epochs and --batch-size")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--val-prompts", help="with --train: comma-separated prompt ids kept out of training, to pick the best version")
    ap.add_argument("--test-prompts", help="with --train: comma-separated prompt ids kept out of training, for the final score")
    ap.add_argument("--eval-prompts", help="with --train: prompts file holding validation and test prompts not in the training file")
    ap.add_argument("--ref", required=True, help="the commit of the current skill")
    ap.add_argument("--graded", help="graded.json of the batch to learn from")
    ap.add_argument("--run-batch", action="store_true", help="run and grade that batch first, instead of --graded")
    ap.add_argument("--batch-prompts", help="comma-separated prompt ids the improver learns from (default: all)")
    ap.add_argument("--probe-prompts", help="comma-separated prompt ids of the probe (default: select_probe)")
    ap.add_argument("--procedure", default=str(HERE / "improver_gated"), help="folder with IMPROVER.md and gate.py")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted step from its step.json")
    ap.add_argument("--no-gate", action="store_true", help="apply the first candidate of each step without a probe or a gate")
    ap.add_argument("--start-arm", help="with --train: reuse this arm's validation batch of the starting skill")
    ap.add_argument("--memory", action="store_true", help="with --train: show the improver each rule's history (rule_memory.py)")
    a = ap.parse_args()
    if not (a.graded or a.run_batch):
        ap.error("give --graded or --run-batch")
    if a.train:
        if not (a.epochs and a.batch_size):
            ap.error("--train needs --epochs and --batch-size")
        if a.dry_run or a.batch_prompts or a.probe_prompts or a.step is not None:
            ap.error("--train chooses its own steps, batches and probes")
        train(a)
    elif a.step is None:
        ap.error("give --step or --train")
    else:
        step(a)


if __name__ == "__main__":
    main()
