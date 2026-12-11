"""Run one self-improvement experiment, from start to end, and write its results folder.

  python rsi/loop/run_experiment.py <results folder> [--seed 0] [--export-only]
  python rsi/loop/run_experiment.py <results folder> --repeat-tests 3 [--sets test_improvement]
  python rsi/loop/run_experiment.py <results folder> --evaluate split_v2 --runs 3 [--sets validation,test_improvement] [--versions start,best,epochs]

The results folder holds experiment.json, which says what to run; this script fills the rest of the folder. Its place
says what it is. Current curated exports use rsi/results/<luna|haiku>/<gated|direct|memory>/;
older exports remain under split_v1/. An explicit arm keeps the original experiment identity after relocation. For each
seed it trains with loop.py, resuming whatever already ran, runs each test set with the starting skill and with the
version chosen on validation, writes the folder and refreshes the overview page. Running the same command again
continues where it stopped, for example after a usage limit. --export-only runs nothing and only rewrites the folder
and the page from what already ran.

--repeat-tests N runs nothing else: after training has finished, it runs each test set again (both the starting skill
and the chosen version) until each has N runs, as batches <batch>-r2, <batch>-r3, ... One run per prompt is noisy, so
the repetitions give each prompt a pass count out of N. --sets limits this to some test sets. The export puts them in
before_training_rK/ and after_training_rK/ and writes repeats.json, each prompt's passes over all runs.

experiment.json:
  model           executor model, for example "haiku"
  improver        model that proposes the rules (optional, default "sonnet")
  skill           {"name": "full_skill", "commit": "4748f1b"}: the starting skill
  split           a split in rsi/requests/ (for example "split_v1"): training, validation, test_improvement, test_retention
  training_split  optional source split for reused training; preserves the original prompt ordering
  arm             optional stable experiment ID, independent of the folder name
or, instead of split:
  training        datasets to train on (names from rsi/requests/datasets.json)
  validation      datasets to choose the best version on
  test            test sets; each is a list of datasets, and its folder is their names joined by "+"
then:
  epochs, batch_size, seeds
  concurrency     runs at the same time (optional, default 3; the environment variable RPOD_CONCURRENCY overrides it)
  gate            false applies the improver's first rule at every step, with no probe and no gate (optional)
  k               rules the improver proposes at each step (optional, default 2)
  procedure       folder in rsi/loop/ with the improver's IMPROVER.md (optional, default "improver")
  memory          true shows the improver the history of each learned rule and each prompt's previous verdict
                  (rule_memory.py; optional)
  failure_reason  true asks the agent to end with one line saying why the run fails, which the improver's report
                  shows first (optional)
  start_from      a sibling folder with the same model, skill and prompts whose starting-skill batches (validation and
                  tests before training) are reused instead of run again (optional)
  evaluate        false trains only: no validation and no test, and SKILL_best.md is the last version. For runs whose
                  versions are evaluated later on other sets (optional)
A dataset is a name, or {"dataset": name, "ids": [...]} for part of it. The training prompts must split into equal
batches.

To add epochs to a finished experiment, raise "epochs" in experiment.json and run the same command: finished steps
and validations are kept, the new epochs run, and the test sets run again only if the chosen version changed.
"""
import argparse, json, os, pathlib, re, shutil, subprocess, sys
from results_layout import evaluation_folder

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
SKILL_MD = ".claude/skills/rpod-constraint-integration/SKILL.md"
GRADING = REPO / "test-results" / "grading"
SI = REPO / "test-results" / "self_improvement"
DATASETS = REPO / "rsi" / "requests" / "datasets.json"
def load(p):
    data = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    skill = data.get("skill") if pathlib.Path(p).name == "experiment.json" and isinstance(data, dict) else None
    if isinstance(skill, dict) and isinstance(skill.get("commit"), str) and not re.fullmatch(r"[0-9a-f]{7,40}", skill["commit"]):
        # a tag such as initial-skill: batch names and versions need the commit itself
        done = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{skill['commit']}^{{commit}}"],
                              cwd=REPO, capture_output=True, text=True)
        if not done.returncode:  # otherwise left as written: git reports it where the commit is used
            skill["commit"] = done.stdout.strip()
    return data


def clean(text):
    """Remove local paths and personal details from text that goes into git."""
    text = re.sub(r"\\\\\\\\\?\\\\", "", text)
    for sep in (r"\\\\", r"\\", "/"):
        text = re.sub(re.escape(str(REPO)).replace(r"\\", sep) + sep, "", text, flags=re.I)
        text = re.sub(re.escape(str(pathlib.Path.home())).replace(r"\\", sep) + sep, "~/", text, flags=re.I)
    text = text.replace(REPO.as_posix() + "/", "").replace(pathlib.Path.home().as_posix() + "/", "~/")
    # links written as /Users/<name>/... or /c/Users/<name>/... (no drive letter, or a POSIX-style one)
    text = re.sub(r"(?:/[A-Za-z]:?)?/Users/" + re.escape(pathlib.Path.home().name) + "/", "~/", text, flags=re.I)
    return re.sub(r"[\w.+-]+@(gmail\.com|ai4i\.it)", "<email removed>", text)


def write_clean(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(clean(pathlib.Path(src).read_text(encoding="utf-8", errors="replace")), encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ datasets
def spec(d):
    return d if isinstance(d, dict) else {"dataset": d}


def set_name(datasets):
    """Folder name of a set: its datasets joined by "+"; a set of a split keeps only its own name (test_improvement)."""
    return "+".join(spec(d)["dataset"].split("/")[-1] for d in datasets)


def expand(exp):
    """A split stands for its four sets. "evaluate": false keeps only the training."""
    if "split" in exp:
        s = exp["split"]
        training_split = exp.get('training_split', s)
        exp = {**exp, "training": [f"{training_split}/training"], "validation": [f"{s}/validation"], "test": [[f"{s}/test_improvement"], [f"{s}/test_retention"]]}
    if exp.get("evaluate") is False:
        exp = {**exp, "validation": [], "test": []}
    return exp


def resolve(datasets):
    """Prompts and mapping entries of a list of datasets, in order."""
    reg = load(DATASETS)["datasets"]
    prompts, mapping = [], {}
    for d in map(spec, datasets):
        entry = reg[d["dataset"]]
        rows = load(REPO / entry["prompts"])
        if d.get("ids"):
            keep = set(d["ids"])
            rows = [p for p in rows if p["id"] in keep]
        prompts += rows
        known = {p["id"]: p for p in load(REPO / entry["mapping"])["prompts"]}
        mapping.update({p["id"]: known[p["id"]] for p in rows})
    return prompts, mapping


def arm_base(folder):
    exp = load(folder / "experiment.json")
    return exp.get('arm') or f"{exp['model']}-{exp['skill']['name']}-{folder.name}".replace("+", "_")


def start_base(folder):
    """The arm whose starting-skill batches (validation before training, tests before training) this experiment uses:
    its own, or with "start_from" those of a sibling folder that has the same model, skill and prompts."""
    exp = load(folder / "experiment.json")
    if not exp.get("start_from"):
        return arm_base(folder)
    other = folder.parent / exp["start_from"]
    theirs = load(other / "experiment.json")
    same = ("model", "skill", "split", "training_split", "training", "validation", "test", "failure_reason")
    if any(exp.get(k) != theirs.get(k) for k in same):
        raise SystemExit(f"start_from {exp['start_from']}: model, skill or prompts differ from this experiment")
    return arm_base(other)


def before_batch(folder, name):
    return f"si-{start_base(folder)}-before-{name.replace('+', '_')}"


def inputs(folder, exp):
    """Write the training prompts, the validation and test prompts and one mapping for all of them."""
    base = SI / arm_base(folder)
    base.mkdir(parents=True, exist_ok=True)
    train, m = resolve(exp["training"])
    val, mv = resolve(exp.get("validation", []))
    tests = [resolve(t) for t in exp.get("test", [])]
    mapping = {**m, **mv}
    for _, mt in tests:
        mapping.update(mt)
    (base / "train_prompts.json").write_text(json.dumps(train, indent=1), encoding="utf-8")
    (base / "validation_prompts.json").write_text(json.dumps(val, indent=1), encoding="utf-8")
    (base / "mapping.json").write_text(json.dumps({"about": f"All prompts of {folder.name}", "prompts": list(mapping.values())}, indent=1), encoding="utf-8")
    return base, val, [p for p, _ in tests]


# ------------------------------------------------------------------ runs
def setup_env(exp, base):
    os.environ["TRAIN_PROMPTS"] = str(base / "train_prompts.json")
    os.environ["FEAS_MAPPING"] = str(base / "mapping.json")
    os.environ["EXECUTOR_MODEL"] = exp["model"]
    # RPOD_CONCURRENCY (environment) overrides it on a machine with room for more runs; results do not depend on it.
    os.environ["CONCURRENCY"] = os.environ.get("RPOD_CONCURRENCY") or str(exp.get("concurrency", 3))
    os.environ["IMPROVER_MODEL"] = exp.get("improver", "sonnet")
    executor = exp.get("executor_backend", "codex" if exp["model"].startswith("gpt-") else "claude")
    improver = exp.get("improver_backend", "")
    if executor not in ("claude", "codex", "pi") or improver not in ("", "pi"):
        raise ValueError("Unknown executor_backend or improver_backend")
    os.environ["EXECUTOR"] = executor
    os.environ["IMPROVER_BACKEND"] = improver
    os.environ["FAILURE_REASON"] = "1" if exp.get("failure_reason") else ""
    os.environ["K"] = str(exp.get("k", 2))


def after_batch(folder, seed, name):
    """The batch of a test set run with a seed's best version. Its name holds that version's commit, so extending the
    training (more epochs) runs the test again instead of reusing the result of an earlier best version."""
    best = load(SI / f"{arm_base(folder)}-s{seed}" / "train.json")["best"][:7]
    return f"si-{arm_base(folder)}-s{seed}-after-{best}-{name.replace('+', '_')}"


def train(folder, exp, base, val, seed):
    if len(load(base / "train_prompts.json")) % exp["batch_size"]:
        raise SystemExit(f"the training prompts do not split into equal batches of {exp['batch_size']}")
    arm = f"{arm_base(folder)}-s{seed}"
    cmd = [sys.executable, "-u", str(HERE / "loop.py"), "--train", "--run-batch", "--resume", "--arm", arm, "--ref", exp["skill"]["commit"],
           "--epochs", str(exp["epochs"]), "--batch-size", str(exp["batch_size"]), "--eval-prompts", str(base / "validation_prompts.json")]
    if val:
        cmd += ["--val-prompts", ",".join(p["id"] for p in val)]
    if exp.get("gate") is False:
        cmd += ["--no-gate"]
    cmd += ["--procedure", str(HERE / exp.get("procedure", "improver_gated"))]
    if exp.get("memory"):
        cmd += ["--memory"]
    if exp.get("start_from"):
        cmd += ["--start-arm", f"{start_base(folder)}-s{seed}"]
    subprocess.run(cmd, cwd=REPO, env=dict(os.environ, SEED=str(seed)), check=True)


def repeats(batch):
    """The batch and its graded repetitions (batch-r2, batch-r3, ...), in order."""
    found = [b.name for b in GRADING.glob(f"{batch}-r*")
             if re.fullmatch(re.escape(batch) + r"-r\d+", b.name) and (b / "graded.json").exists()]
    return [batch] + sorted(found, key=lambda n: int(n.rsplit("-r", 1)[1]))


def run_tests(folder, exp, tests, seeds, times=1, only=None):
    """Each test set with the starting skill once and with each seed's best version. With times > 1, both again as
    batches <batch>-r2 ... -r<times>, one repetition of every set at a time, so a stop leaves the two sides even."""
    sys.path.insert(0, str(HERE))
    import loop as L
    work = SI / arm_base(folder) / "tests"
    work.mkdir(parents=True, exist_ok=True)
    sets = [(set_name(t), prompts) for t, prompts in zip(exp.get("test", []), tests) if not only or set_name(t) in only]
    best = {seed: L.git("rev-parse", f"si/{arm_base(folder)}-s{seed}-best").decode().strip() for seed in seeds}
    for r in range(1, times + 1):
        tag = "" if r == 1 else f"-r{r}"
        for name, prompts in sets:
            before = before_batch(folder, name)
            if r == 1 and exp.get("start_from"):  # read only: another experiment's batch is never run or cleaned from here
                if not (GRADING / before / "graded.json").exists():
                    raise SystemExit(f"start_from: {before} was never graded")
            else:
                L.graded_rows(exp["skill"]["commit"], prompts, before + tag, work, reuse=True)
            for seed in seeds:
                L.graded_rows(best[seed], prompts, after_batch(folder, seed, name) + tag, work, reuse=True)


def versions_of(folder, names):
    """The skill versions to evaluate, as {name: commit}: "start", and for each trained seed N "sN-best" (the version
    the experiment chose) or "sN-epochE" (the skill at the end of epoch E), read from seed-N/train.json."""
    exp = load(folder / "experiment.json")
    out = {"start": exp["skill"]["commit"]} if "start" in names else {}
    trained = sorted(folder.glob("seed-*/train.json"))
    if ("best" in names or "epochs" in names) and not trained:
        raise SystemExit(f"{folder.name}: no trained seed to evaluate (seed-N/train.json missing)")
    for tj in trained:
        log, s = load(tj), tj.parent.name.split("-")[1]
        # Never score an unfinished training (for example a job started after a training job that failed).
        steps_per_epoch = len(load(SI / arm_base(folder) / "train_prompts.json")) // exp["batch_size"]
        if len(log["steps"]) < exp["epochs"] * steps_per_epoch:
            raise SystemExit(f"{folder.name} seed {s}: training has {len(log['steps'])} of "
                             f"{exp['epochs'] * steps_per_epoch} steps; finish it before evaluating")
        if "best" in names and log.get("best"):
            out[f"s{s}-best"] = log["best"]
        if "epochs" in names:
            ends = {}
            for step in log["steps"]:
                ends[step["epoch"] + 1] = step["commit"]
            out.update({f"s{s}-epoch{e}": c for e, c in sorted(ends.items())})
    return out


def evaluate(folder, exp, split, sets, names, runs):
    """Run each version on each set of another split, `runs` times, one prompt at a time in the bookkeeping: the batch
    of run k is ev-<model>-<commit>-<split>-<set>-r<k>, and prompts later added to the set run in -add<n> batches, so
    nothing that already ran is run again. Batches are shared between experiments with the same model and commit
    (the starting skill). Writes eval/<split>/summary.json: each version's passes per run and each prompt's count."""
    sys.path.insert(0, str(HERE))
    import loop as L
    work = SI / arm_base(folder) / "eval"
    work.mkdir(parents=True, exist_ok=True)
    versions = versions_of(folder, names)
    mapping = {}
    for name in sets:
        mapping.update(resolve([f"{split}/{name}"])[1])
    path = work / f"mapping-{split}.json"
    path.write_text(json.dumps({"about": f"{split}: {', '.join(sets)}", "prompts": list(mapping.values())}, indent=1), encoding="utf-8")
    os.environ["FEAS_MAPPING"] = str(path)  # the judge reads this split's constraints
    summary = {"split": split, "model": exp["model"], "runs": runs, "versions": versions, "sets": {}}
    for name in sets:
        prompts, _ = resolve([f"{split}/{name}"])
        ids = [p["id"] for p in prompts]
        table = summary["sets"].setdefault(name, {})
        for version, commit in versions.items():
            per_run, count = [], dict.fromkeys(ids, 0)
            for k in range(1, runs + 1):
                base_id = f"ev-{exp['model']}-{commit[:7]}-{split}-{name}-r{k}"
                done, n = {}, 0
                while True:  # the batch, then each -add<n> batch that exists
                    batch = base_id if n == 0 else f"{base_id}-add{n}"
                    graded = GRADING / batch / "graded.json"
                    if not graded.exists():
                        break
                    bad = L.errored_runs(batch)  # runs that ended in an error run again, in an -add batch
                    done.update({r["prompt"]: r["verdict"] for r in load(graded)["runs"] if r["run"] not in bad})
                    n += 1
                missing = [p for p in prompts if p["id"] not in done]
                if missing:
                    batch = base_id if n == 0 else f"{base_id}-add{n}"
                    print(f"{version} {name} run {k}: {len(missing)} prompts ({batch})", flush=True)
                    done.update({r["prompt"]: r["verdict"] for r in L.graded_rows(commit, missing, batch, work, reuse=True)})
                verdicts = [done[i] for i in ids]
                per_run.append(verdicts.count("pass"))
                for i in ids:
                    count[i] += done[i] == "pass"
            table[version] = {"passes_per_run": per_run, "of": len(ids), "prompts": count}
            print(f"{version} {name}: {per_run} of {len(ids)}", flush=True)
    out = evaluation_folder(folder, split) / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():  # another call may have scored other sets or versions: keep them
        old = load(out)
        for name, table in old.get("sets", {}).items():
            summary["sets"][name] = {**table, **summary["sets"].get(name, {})}
        summary["versions"] = {**old.get("versions", {}), **versions}
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    return summary


def repeat_table(before, after):
    """Each prompt's passes with the starting skill and with the chosen version, over all their graded runs."""
    def passes(batches):
        count = {}
        for b in batches:
            for row in load(GRADING / b / "graded.json")["runs"]:
                count[row["prompt"]] = count.get(row["prompt"], 0) + (row["verdict"] == "pass")
        return count
    b, a = passes(before), passes(after)
    total = lambda bs: [sum(r["verdict"] == "pass" for r in load(GRADING / x / "graded.json")["runs"]) for x in bs]
    return {"about": "passes of each prompt over all runs: [starting skill, chosen version]",
            "runs": {"before_training": before, "after_training": after},
            "passes_per_run": {"before_training": total(before), "after_training": total(after)},
            "better_after": sorted(p for p in a if a[p] > b.get(p, 0)),
            "worse_after": sorted(p for p in a if a[p] < b.get(p, 0)),
            "prompts": {p: [b.get(p, 0), a.get(p, 0)] for p in sorted(set(a) | set(b))}}


# ------------------------------------------------------------------ export
def skill_at(ref):
    done = subprocess.run(["git", "show", f"{ref}:{SKILL_MD}"], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    return done.stdout if done.returncode == 0 else None


def export_batch(batch, dest):
    """One batch of runs as the campaign folders keep it: facts.json (rsi/analysis/collect.py) and graded.json (the
    judge). Returns its counts, or None when the batch was never graded."""
    graded = GRADING / batch / "graded.json"
    if not graded.exists():
        return None
    dest.mkdir(parents=True, exist_ok=True)
    write_clean(graded, dest / "graded.json")
    tmp = dest / "facts.tmp.json"
    done = subprocess.run([sys.executable, str(REPO / "rsi" / "analysis" / "collect.py"), batch, str(tmp)], cwd=REPO, capture_output=True, text=True)
    if done.returncode == 0 and tmp.exists():
        write_clean(tmp, dest / "facts.json")
    tmp.unlink(missing_ok=True)
    v = [r["verdict"] for r in load(graded)["runs"]]
    return {"pass": v.count("pass"), "fail": v.count("fail"), "pending": v.count("pending"), "of": len(v)}


def export_seed(arm, dst, val_name, sets, start_val=None):
    """One trained arm: training/ (every step), validation/<val_name>/, and the folders in sets, which map a folder
    (for example "test/setH") to {sub-folder: batch id} (for example {"before_training": ..., "after_training": ...}).
    start_val: the validation batch of the starting skill when it belongs to another arm."""
    src = SI / arm
    summary = {"arm": arm, "training": [], "validation": {}, "sets": {}}
    write_clean(src / "train.json", dst / "train.json")
    for step in sorted(src.glob("step-*"), key=lambda p: int(p.name.split("-")[1])):
        n, out = step.name.split("-")[1], dst / "training" / step.name
        for name in ("step.json", "candidates.json", "report.md"):
            if (step / name).exists():
                write_clean(step / name, out / name)
        for part, folder in (("batch", "batch"), ("current", "probe_current"), ("cand-1", "probe_cand-1"), ("cand-2", "probe_cand-2"), ("cand-3", "probe_cand-3")):
            export_batch(f"si-{arm}-{n}-{part}", out / folder)
        state = load(step / "step.json")
        skill = skill_at(state["branch_now"]) if state.get("branch_now") else None
        if skill:
            (out / "SKILL.md").write_text(skill, encoding="utf-8", newline="\n")
        summary["training"].append({"step": int(n), "failed": len(state.get("failed", [])), "winner": state.get("winner"),
                                    "gate": [{k: g[k] for k in ("candidate", "score", "accepted")} for g in state.get("gate") or []]})
    vals = sorted(GRADING.glob(f"si-{arm}-val-*"), key=lambda b: (not b.name.endswith("-start"), b.name)) if val_name != "none" else []
    if start_val:
        vals = [GRADING / start_val] + [b for b in vals if not b.name.endswith("-start")]
    for b in vals:
        tag = b.name.split("-val-")[1]
        name = "before_training" if tag == "start" else f"after_epoch_{int(tag) + 1}"
        summary["validation"][name] = export_batch(b.name, dst / "validation" / val_name / name)
    for folder, batches in sets.items():
        summary["sets"][folder] = {sub: export_batch(batch, dst / folder / sub) for sub, batch in batches.items()}
    best = load(src / "train.json").get("best")
    if best and skill_at(best):
        (dst / "SKILL_best.md").write_text(skill_at(best), encoding="utf-8", newline="\n")
    (dst / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    return summary


def page_config(dst, skill_file, val_name, summary, notes=None):
    """The overview page's sections for one arm, in the order of summary.json."""
    rel = lambda p: p.relative_to(REPO).as_posix()
    groups = []
    if summary["validation"]:
        groups.append({"title": f"Validation: {val_name}", "runs": [{"label": k.replace("_", " "), "graded": rel(dst / "validation" / val_name / k / "graded.json")} for k in summary["validation"]]})
    for folder, subs in summary["sets"].items():
        runs = [{"label": s.replace("_", " "), "graded": rel(dst / folder / s / "graded.json")} for s, c in subs.items() if c]
        if runs:
            head, _, rest = folder.partition("/")
            title = head.replace("_", " ").capitalize() + (f": {rest}" if rest else "")
            groups.append({"title": title, "runs": runs, "note": (notes or {}).get(folder)})
    return {"skill_file": rel(skill_file), "groups": groups}


def export(folder, exp, seeds):
    """Fill the results folder as its README describes, and write the configuration of the overview page."""
    (folder / "SKILL_start.md").write_text(skill_at(exp["skill"]["commit"]), encoding="utf-8", newline="\n")
    val_name = set_name(exp.get("validation", [])) or "none"
    for seed in seeds:
        arm = f"{arm_base(folder)}-s{seed}"
        if not (SI / arm / "train.json").exists():
            continue
        sets, tables = {}, {}
        dst = folder / f"seed-{seed}"
        for t in exp.get("test", []):
            name = set_name(t)
            before, after = repeats(before_batch(folder, name)), repeats(after_batch(folder, seed, name))
            # repetitions of an earlier best version stay in test-results/ only, never next to the current one
            for old in [*(dst / "test" / name).glob("*_r[0-9]*"), dst / "test" / name / "repeats.json"]:
                if old.is_dir():
                    shutil.rmtree(old)
                else:
                    old.unlink(missing_ok=True)
            sets[f"test/{name}"] = {"before_training": before[0], "after_training": after[0],
                                    **{f"before_training_r{k}": b for k, b in enumerate(before[1:], 2)},
                                    **{f"after_training_r{k}": b for k, b in enumerate(after[1:], 2)}}
            if len(before) > 1 or len(after) > 1:
                tables[dst / "test" / name / "repeats.json"] = repeat_table(before, after)
        start_val = f"si-{start_base(folder)}-s{seed}-val-start" if exp.get("start_from") and exp.get("validation") else None
        summary = export_seed(arm, dst, val_name, sets, start_val)
        for path, table in tables.items():
            path.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8", newline="\n")
        (SI / arm / "full_runs.json").write_text(json.dumps(page_config(dst, dst / "SKILL_best.md", val_name, summary), indent=1), encoding="utf-8")
    notes = []
    if exp.get("gate") is False:
        notes.append("No gate: every step applies the improver's first rule, with no probe, so the `probe_*` folders are absent.")
    if exp.get("evaluate") is False:
        notes.append("Training only (`evaluate`: false): no validation or test was run here, and `SKILL_best.md` is the "
                     "last version. The versions are evaluated separately, on other sets.")
    elif exp.get("start_from"):
        notes.append(f"The starting skill's batches (validation and tests before training) are those of `../{exp['start_from']}/`.")
    (folder / "README.md").write_text(readme(folder, exp, " ".join(notes)), encoding="utf-8", newline="\n")


def describe(datasets):
    return " + ".join(f"`{spec(d)['dataset']}`" + (f" ({len(spec(d)['ids'])} prompts)" if spec(d).get("ids") else "") for d in datasets)


def readme(folder, exp, notes=""):
    fence = "`" * 3
    val = set_name(exp.get("validation", []))
    tests = ("    " + ", ".join(f"{set_name(t)}/" for t in exp.get("test", []))).ljust(29) + "one folder per test set" if exp.get("test") else ""
    trained_on = exp.get("split") or set_name(exp["training"])
    lines = [f"# {exp['skill']['name']}, trained on {trained_on}", "",
             f"Self-improvement starting from `{exp['skill']['name']}` (`SKILL_start.md`), executor {exp['model']}, improver {exp.get('improver', 'sonnet')}. "
             f"{exp['epochs']} epochs, batch {exp['batch_size']}, seed{'s' if len(exp['seeds']) > 1 else ''} {', '.join(map(str, exp['seeds']))}. "
             "Datasets: `rsi/requests/README.md`. Exact settings and prompt ids: `experiment.json`.", "",
             *([f"- Split: `{exp['split']}`, described in `rsi/requests/{exp['split']}/README.md`."] if exp.get("split") else []),
             f"- Training: {describe(exp['training'])}.",
             f"- Validation: {describe(exp.get('validation', [])) or 'none'}.",
             *[f"- Test: {describe(t)}." for t in exp.get("test", [])]]
    if notes:
        lines += ["", notes]
    lines += ["", "Results: `seed-N/summary.json` and the overview page `rsi/results/historical/rsi_experiments.html`.", "", "## Structure", "", fence,
              "experiment.json              what was run",
              "SKILL_start.md               the starting skill",
              "seed-N/",
              "  train.json                 the loop's log: settings, steps, validation scores, the best version",
              "  summary.json               the counts of every batch below and the gate of every step",
              "  SKILL_best.md              the version chosen on validation; the learned rules are the last section",
              "  training/",
              "    step-K/",
              "      SKILL.md               the skill at the end of step K",
              "      report.md              what the improver read: the failed runs and 3 passing ones in full, the others short",
              "      candidates.json        the rules the improver proposed",
              "      step.json              batch, failures, probe, each candidate's results, the gate, the winner",
              "      batch/                 the training batch, run with the skill of the start of the step",
              "      probe_current/         the probe, run again with that skill: the gate's reference",
              "      probe_cand-K/          the probe, run with each candidate rule"]
    if val:
        lines += ["  validation/", f"    {val}/", "      before_training/       with the starting skill", "      after_epoch_E/         with the skill at the end of epoch E"]
    if tests:
        lines += ["  test/", tests, "      before_training/       with the starting skill (the same batch in every seed)",
                  "      after_training/        with SKILL_best.md",
                  "      *_rK/, repeats.json    only after --repeat-tests: run K of the same batch, each prompt's passes"]
    lines += [fence, "", "Every batch folder holds `graded.json` and `facts.json`, described in `rsi/results/README.md`."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="results folder holding experiment.json")
    ap.add_argument("--seed", type=int, help="run only this seed")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--repeat-tests", type=int, metavar="N", help="after training: run the test sets until each side has N runs")
    ap.add_argument("--sets", help="with --repeat-tests or --evaluate: comma-separated sets (for example test_improvement)")
    ap.add_argument("--evaluate", metavar="SPLIT", help="run nothing else: evaluate the versions on the sets of this split")
    ap.add_argument("--runs", type=int, default=1, help="with --evaluate: runs of each prompt")
    ap.add_argument("--versions", default="start,best", help="with --evaluate: start, best and/or epochs (default start,best)")
    a = ap.parse_args()
    folder = pathlib.Path(a.folder).resolve()
    exp = expand(load(folder / "experiment.json"))
    seeds = [a.seed] if a.seed is not None else exp["seeds"]
    base, val, tests = inputs(folder, exp)
    setup_env(exp, base)
    if a.evaluate:
        sets = a.sets.split(",") if a.sets else ["validation", "test_improvement", "test_retention"]
        evaluate(folder, exp, a.evaluate, sets, a.versions.split(","), a.runs)
        return
    if a.repeat_tests:
        for seed in seeds:
            if not (SI / f"{arm_base(folder)}-s{seed}" / "train.json").exists():
                raise SystemExit(f"--repeat-tests: seed {seed} has not been trained")
        only = a.sets.split(",") if a.sets else None
        unknown = set(only or []) - {set_name(t) for t in exp.get("test", [])}
        if unknown:
            raise SystemExit(f"--sets: no test set named {', '.join(sorted(unknown))}")
        run_tests(folder, exp, tests, seeds, a.repeat_tests, only)
    elif not a.export_only:
        for seed in seeds:
            train(folder, exp, base, val, seed)
        run_tests(folder, exp, tests, seeds)
    export(folder, exp, exp["seeds"])
    sys.path.insert(0, str(HERE))
    import rsi_overview as O
    try:
        page = O.refresh()
    except Exception as e:  # other jobs may be writing the same overview folder (cluster)
        page = f"not refreshed ({e})"
    print("Results:", folder, "| page:", page)


if __name__ == "__main__":
    main()
