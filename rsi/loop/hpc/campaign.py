"""Prepare a reviewed Slurm queue, or execute one stage inside an existing clone.

The plan command is entirely local: it never connects to or submits to Slurm.
The worker reuses the existing training, executor and isolation code unchanged.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_experiment as R
from results_layout import current_folder, NEW_MODELS

VARIANTS = {
    "gated": "train_split_v1",
    "direct": "train_split_v1_no_gate_one_rule",
    "memory": "train_split_v1_no_gate_memory",
}
MODELS = {"haiku": "claude-haiku-5-5", "luna": "gpt-6-luna"}
SPLIT = "split_v2"
RUNS = 3
SET_RUNS = {"validation": RUNS, "test_improvement": RUNS, "test_retention": 1}  # test_retention is near 100%: one run checks for regressions


def epoch_versions(folder, seed):
    """Read only the requested seed; reject stale or incomplete exported training."""
    exp = R.load(folder / "experiment.json")
    train = R.load(folder / f"seed-{seed}" / "train.json")
    prompts = R.resolve(R.expand(exp)["training"])[0]
    per_epoch, remainder = divmod(len(prompts), exp["batch_size"])
    if remainder or not per_epoch:
        raise ValueError("Training prompts do not divide into nonempty batches")
    expected = per_epoch * exp["epochs"]
    steps = train["steps"]
    if [s["step"] for s in steps] != list(range(1, expected + 1)):
        raise ValueError(f"{folder.name} seed {seed}: training is incomplete; expected {expected} steps")
    versions = {"start": exp["skill"]["commit"]}
    for epoch in range(exp["epochs"]):
        group = steps[epoch * per_epoch:(epoch + 1) * per_epoch]
        if any(s["epoch"] != epoch for s in group):
            raise ValueError("Training epoch numbers do not match the experiment")
        versions[f"s{seed}-epoch{epoch + 1}"] = group[-1]["commit"]
    return versions


def evaluate_versions(folder, exp, versions, sets, *, batch_tag=None):
    """Evaluate explicit commits with the existing batch IDs and cached grades.

    This is orchestration only: L.graded_rows invokes the unmodified batch runner.
    Separate stages for a model are serialized because they share baseline batches.
    """
    out = R.evaluation_folder(folder, SPLIT) / "summary.json"
    old = R.load(out) if out.exists() else None
    if old and (old["model"] != exp["model"] or old["split"] != SPLIT or old["runs"] != RUNS):
        raise ValueError("Existing evaluation summary has incompatible model, split or repetitions")
    import loop as L  # setup_env must happen before loop's model/config is loaded
    work = R.SI / R.arm_base(folder) / "eval"
    work.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for name in sets:
        mapping.update(R.resolve([f"{SPLIT}/{name}"])[1])
    mapping_path = work / f"mapping-{SPLIT}.json"
    mapping_path.write_text(json.dumps({"about": f"{SPLIT}: {', '.join(sets)}",
                                       "prompts": list(mapping.values())}, indent=1), encoding="utf-8")
    os.environ["FEAS_MAPPING"] = str(mapping_path)
    summary = {"split": SPLIT, "model": exp["model"], "runs": RUNS, "runs_per_set": SET_RUNS,
               "versions": versions, "sets": {}}
    for name in sets:
        prompts = R.resolve([f"{SPLIT}/{name}"])[0]
        ids = [p["id"] for p in prompts]
        table = summary["sets"].setdefault(name, {})
        for version, commit in versions.items():
            per_run, count = [], dict.fromkeys(ids, 0)
            for k in range(1, SET_RUNS[name] + 1):
                prefix = 'ev' if batch_tag is None else f'ev-{batch_tag}'
                if not re.fullmatch(r'[a-zA-Z0-9_-]+', prefix):
                    raise ValueError('Unsafe evaluation batch tag')
                base_id = f"{prefix}-{exp['model']}-{commit[:7]}-{SPLIT}-{name}-r{k}"
                done, n = {}, 0
                while True:
                    batch = base_id if n == 0 else f"{base_id}-add{n}"
                    graded = R.GRADING / batch / "graded.json"
                    if not graded.exists():
                        break
                    bad = L.errored_runs(batch)  # a run that ended in an error runs again
                    done.update({r["prompt"]: r["verdict"] for r in R.load(graded)["runs"]
                                 if r["prompt"] in count and r["verdict"] in ("pass", "fail") and r.get("run", r["prompt"]) not in bad})
                    n += 1
                missing = [p for p in prompts if p["id"] not in done]
                if missing:
                    batch = base_id if n == 0 else f"{base_id}-add{n}"
                    print(f"{version} {name} run {k}: {len(missing)} prompts ({batch})", flush=True)
                    rows = L.graded_rows(commit, missing, batch, work, reuse=True)
                    done.update({r["prompt"]: r["verdict"] for r in rows})
                if any(done.get(p) not in ("pass", "fail") for p in ids):
                    raise ValueError(f"{batch}: missing or pending verdicts; stop before selection/tests")
                verdicts = [done[p] for p in ids]
                per_run.append(verdicts.count("pass"))
                for p in ids:
                    count[p] += done[p] == "pass"
            table[version] = {"passes_per_run": per_run, "of": len(ids), "prompts": count}
            print(f"{version} {name}: {per_run} of {len(ids)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if old:
        for name, table in old.get("sets", {}).items():
            summary["sets"][name] = {**table, **summary["sets"].get(name, {})}
        summary["versions"] = {**old.get("versions", {}), **versions}
    atomic_json(out, summary)
    return summary


def choose_validation(summary, versions, prompt_ids):
    """Maximize total passes over equal repetitions; ties prefer start/earlier epoch."""
    if summary["split"] != SPLIT or summary["runs"] != RUNS:
        raise ValueError("Selection requires three repetitions of split_v2 validation")
    table = summary["sets"]["validation"]
    scores = {}
    for version, commit in versions.items():
        if summary["versions"].get(version) != commit:
            raise ValueError(f"Stale or missing validation commit for {version}")
        row = table[version]
        values = row["passes_per_run"]
        counts = row["prompts"]
        if (row["of"] != len(prompt_ids) or set(counts) != set(prompt_ids)
                or len(values) != RUNS
                or any(type(v) is not int or not 0 <= v <= len(prompt_ids) for v in values)
                or any(type(v) is not int or not 0 <= v <= RUNS for v in counts.values())
                or sum(values) != sum(counts.values())):
            raise ValueError(f"Incomplete or inconsistent validation results for {version}")
        scores[version] = sum(values)
    best = max(versions, key=lambda name: scores[name])
    return {"split": SPLIT, "runs": RUNS, "versions": versions,
            "criterion": "maximum validation passes; ties prefer start, then earliest epoch",
            "validation_passes": scores, "selected_version": best, "selected_commit": versions[best]}


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def worker(stage, relative_folder, seed):
    folder = (R.REPO / relative_folder).resolve()
    allowed = {(R.REPO / f"rsi/results/{model}/self_improvement/full_skill/{variant}").resolve(): model
               for model in MODELS.values() for variant in VARIANTS.values()}
    allowed.update({current_folder(model, variant, R.REPO).resolve(): model
                    for model in (*MODELS.values(), *NEW_MODELS) for variant in VARIANTS.values()})
    # Qwen also as its own improver (direct procedure), next to Qwen with the Sonnet improver.
    allowed.update({current_folder(model, "direct_qwen_improver", R.REPO).resolve(): model for model in NEW_MODELS})
    # Second training sample (rsi/requests/variants_s1): the loop variants on the variants of the training requests.
    allowed.update({current_folder(model, f"{v}_sample1", R.REPO).resolve(): model
                    for model in (*MODELS.values(), *NEW_MODELS) for v in ("gated", "direct", "memory")})
    if not (folder / "experiment.json").is_file():
        raise ValueError(f"{relative_folder}: no experiment.json")
    exp = R.expand(R.load(folder / "experiment.json"))
    if folder in allowed and exp["model"] != allowed[folder]:
        raise ValueError("Unexpected executor model")
    if stage == "train" and exp.get("evaluate") is not False:
        raise ValueError("Campaign training must be configured training-only; no implicit tests")
    base, val, _ = R.inputs(folder, exp)
    R.setup_env(exp, base)
    if stage == "train":
        R.train(folder, exp, base, val, seed)
        R.export(folder, exp, [seed])
        epoch_versions(folder, seed)  # fail Slurm if export/training did not actually finish
        return
    versions = epoch_versions(folder, seed)
    if stage == "validate":
        evaluate_versions(folder, exp, versions, ["validation"])
        return
    summary_path = R.evaluation_folder(folder, SPLIT) / "summary.json"
    summary = R.load(summary_path)
    if summary["model"] != exp["model"]:
        raise ValueError("Validation summary belongs to another model")
    ids = [p["id"] for p in R.resolve([f"{SPLIT}/validation"])[0]]
    selection = choose_validation(summary, versions, ids)
    selection.update({"model": exp["model"], "seed": seed})
    selection_path = summary_path.with_name(f"selection-seed-{seed}.json")
    if selection_path.exists() and R.load(selection_path) != selection:
        raise ValueError("Validation selection changed after freezing it; review before retesting")
    atomic_json(selection_path, selection)  # freeze before any test results are read
    print(json.dumps(selection), flush=True)
    evaluate_versions(folder, exp, {"start": versions["start"],
                                  f"s{seed}-validation-best": selection["selected_commit"]},
                      ["test_improvement", "test_retention"])


def make_plan(haiku_begin, luna_begin, quota_retry=False):
    jobs = []
    for provider, model in MODELS.items():
        previous = None
        stages = ([('gated', 'train'), ('memory', 'train')] if provider == "haiku" else [('gated', 'train')])
        stages += [(v, 'validate') for v in VARIANTS] + [(v, 'test') for v in VARIANTS]
        for variant, stage in stages:
            key = f"{provider}-{variant}-{stage}"
            jobs.append({"id": key, "stage": stage,
                         "folder": f"rsi/results/{model}/self_improvement/full_skill/{VARIANTS[variant]}",
                         "seed": 0, "concurrency": 20,
                         "quota_retry": quota_retry,
                         "begin": haiku_begin if provider == "haiku" else luna_begin,
                         "afterok": previous})
            previous = key
    return jobs


def submit_script(jobs, campaign_id):
    """Emit Bash for later review/execution; this function cannot submit anything."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", campaign_id):
        raise ValueError("Unsafe campaign ID")
    hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
              for name in ("campaign.py", "campaign.sbatch")}
    lines = ["#!/usr/bin/env bash", "# REVIEWED PLAN ONLY. Running this file submits jobs.",
             "set -euo pipefail", "export TZ=Europe/Rome",
             "module load slurm/slurm/25.05", 'root="$HOME/work/runs"',
             f'manifest="$HOME/work/campaigns/{campaign_id}.tsv"',
             '[[ ! -e "$manifest" ]] || { echo "Campaign already submitted (possibly partly); inspect its manifest." >&2; exit 1; }',
             '[[ -z "$(squeue -h -u "$(id -un)")" ]] || { echo "Queue is not empty; review before submitting." >&2; exit 1; }']
    for begin in sorted({j["begin"] for j in jobs}):
        # Slurm accepts past --begin times as immediate; refuse that silently changed plan.
        lines += [f'[[ $(date -d {shlex.quote(begin)} +%s) -gt $(date +%s) ]] || '
                  '{ echo "A reviewed start time has passed; regenerate the plan." >&2; exit 1; }']
    clones = {}
    for job in jobs:
        folder = job["folder"]
        clone = folder.removeprefix("rsi/results/").replace("/self_improvement/", "_").replace("/", "_") + "-s0"
        clones[folder] = clone
    for folder, clone in clones.items():
        lines += [f'd="$root/{clone}"', f'[[ -f "$d/{folder}/experiment.json" ]]']
        for name, digest in hashes.items():
            lines += [f'actual=$(sha256sum "$d/rsi/loop/hpc/{name}")',
                      f'[[ "${{actual%% *}}" == "{digest}" ]] || {{ echo "Unreviewed {name} in $d" >&2; exit 1; }}']
    lines += ['mkdir -p "$(dirname "$manifest")"',
              # noclobber prevents two simultaneous invocations from submitting duplicates
              '(set -o noclobber; printf "id\\tjobid\\n" > "$manifest")', "declare -A jobids"]
    for job in jobs:
        key = job["id"]
        dep = f' --dependency="afterok:${{jobids[{job["afterok"]}]}}"' if job["afterok"] else ""
        lines += [f'd="$root/{clones[job["folder"]]}"',
                  f'jid=$(sbatch --parsable --begin={shlex.quote(job["begin"])}{dep} '
                  f'--job-name={key} --output="$d.{key}.%j.out" --chdir="$d" '
                  f'--export=ALL,RPOD_CONCURRENCY={job["concurrency"]},RPOD_QUOTA_RETRY={int(job.get("quota_retry", False))} '
                  f'"$d/rsi/loop/hpc/campaign.sbatch" {job["stage"]} '
                  f'{shlex.quote(job["folder"])} --seed {job["seed"]})',
                  '[[ "$jid" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $jid" >&2; exit 1; }',
                  f'jobids[{key}]="$jid"', f'printf "{key}\\t%s\\n" "$jid" | tee -a "$manifest"']
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="local only: print a plan or a Bash submission script")
    plan.add_argument("--haiku-begin", required=True, help="Europe/Rome local ISO datetime")
    plan.add_argument("--luna-begin", required=True, help="Europe/Rome local ISO datetime")
    plan.add_argument("--campaign-id", default="resume-seed0-20261116")
    plan.add_argument("--format", choices=["json", "bash"], default="json")
    plan.add_argument("--quota-retry", action="store_true", help="opt new jobs into same-job quota waits")
    run = sub.add_parser("worker", help="one Slurm worker stage; never submit from this command")
    run.add_argument("stage", choices=["train", "validate", "test"])
    run.add_argument("folder")
    run.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    if args.command == "plan":
        for value in (args.haiku_begin, args.luna_begin):
            parsed = dt.datetime.fromisoformat(value)
            if parsed.tzinfo is not None or value != parsed.isoformat(timespec="seconds"):
                ap.error("Use YYYY-MM-DDTHH:MM:SS, local time Europe/Rome")
        jobs = make_plan(args.haiku_begin, args.luna_begin, quota_retry=args.quota_retry)
        print(json.dumps(jobs, indent=2) if args.format == "json" else submit_script(jobs, args.campaign_id), end="\n")
    else:
        worker(args.stage, args.folder, args.seed)


if __name__ == "__main__":
    main()
