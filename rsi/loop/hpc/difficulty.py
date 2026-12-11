"""Difficulty of the second training sample: the initial skill once on the 80 original training requests and once on
their 80 sampled variants (rsi/requests/variants_s1), with the experiment's executor.

  python rsi/loop/hpc/difficulty.py rsi/results/<model>/direct_reworded [run ...]

Runs are numbered (default 1); run k uses batches diff-<model>-<commit7>-<set>-r<k>, so several jobs can each run one.
Writes <folder>/evaluation/difficulty-r<k>.json per run: passes per set and per request. Batches are cached like the campaign's
(a finished, graded batch is reused), so an interrupted job continues where it stopped.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign as C

R = C.R
SETS = {"originals": "split_v1/training", "variants": "variants_s1/training"}


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    runs = [int(k) for k in sys.argv[2:]] or [1]
    folder = (R.REPO / sys.argv[1]).resolve()
    exp = R.expand(R.load(folder / "experiment.json"))
    if exp.get("training_split") != "variants_s1":
        raise ValueError("difficulty.py compares split_v1 with variants_s1; this experiment trains on something else")
    base, _, _ = R.inputs(folder, exp)
    R.setup_env(exp, base)
    import loop as L  # after setup_env, which fixes the executor model
    work = R.SI / R.arm_base(folder) / "difficulty"
    work.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for dataset in SETS.values():
        mapping.update(R.resolve([dataset])[1])
    mapping_path = work / "mapping-difficulty.json"
    mapping_path.write_text(json.dumps({"about": "split_v1 training and variants_s1 training",
                                        "prompts": list(mapping.values())}, indent=1), encoding="utf-8")
    os.environ["FEAS_MAPPING"] = str(mapping_path)
    commit = exp["skill"]["commit"]
    for k in runs:
        result = {"model": exp["model"], "skill_commit": commit, "run": k, "sets": {}}
        for name, dataset in SETS.items():
            prompts = R.resolve([dataset])[0]
            batch = f"diff-{exp['model']}-{commit[:7]}-{name}-r{k}"
            rows = L.graded_rows(commit, prompts, batch, work, reuse=True)
            verdicts = {r["prompt"]: r["verdict"] for r in rows}
            result["sets"][name] = {"dataset": dataset, "batch": batch, "of": len(prompts),
                                    "passes": sum(v == "pass" for v in verdicts.values()), "verdicts": verdicts}
            print(f"r{k} {name}: {result['sets'][name]['passes']} of {len(prompts)}", flush=True)
        out = R.evaluation_folder(folder, C.SPLIT) / f"difficulty-r{k}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
