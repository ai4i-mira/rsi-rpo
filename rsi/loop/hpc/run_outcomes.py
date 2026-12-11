"""How the executor's evaluation runs ended, per skill version and set: how each run stopped (completed, timeout,
context limit), the grading outcome (pass, fail, no_trajectory), and the median turns and input tokens.

  python rsi/loop/hpc/run_outcomes.py rsi/results/<model>/<condition>

Run in the experiment's clone, where test-results/ still holds the batches. Writes
<folder>/evaluation/run_outcomes.json. Made to explain a validation drop (Qwen memory, epoch 3: runs reaching the time
limit), so the counts behind that explanation are kept with the results.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path.cwd()
TEST_RESULTS = REPO / "test-results"


def status(run_dir):
    path = run_dir / "status.txt"
    if not path.exists():
        return {}
    return dict(line.strip().split("=", 1) for line in path.read_text(errors="replace").splitlines() if "=" in line)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = REPO / sys.argv[1]
    summary = json.loads((folder / "evaluation" / "summary.json").read_text(encoding="utf-8"))
    model = summary["model"]
    out = {"model": model, "about": __doc__.split("\n\n")[0], "versions": {}}
    for version, commit in summary["versions"].items():
        for name, data in summary["sets"].items():
            if version not in data:
                continue
            ends, outcomes, turns, tokens, runs = Counter(), Counter(), [], [], 0
            for k in range(1, len(data[version]["passes_per_run"]) + 1):
                batch = f"ev-{model}-{commit[:7]}-split_v2-{name}-r{k}"
                graded = TEST_RESULTS / "grading" / batch / "graded.json"
                if not graded.exists():
                    continue
                runs += 1
                for row in json.loads(graded.read_text(encoding="utf-8"))["runs"]:
                    outcomes[row["outcome"]] += 1
                    st = status(TEST_RESULTS / "rpod-batch" / batch / row["run"])
                    ends[st.get("terminal_reason", "unknown")] += 1
                    if (st.get("num_turns") or "None") != "None":
                        turns.append(int(st["num_turns"]))
                    if (st.get("input_tokens") or "None") != "None":
                        tokens.append(int(st["input_tokens"]))
            if runs:
                out["versions"].setdefault(version, {})[name] = {
                    "batches": runs, "run_end": dict(ends), "grading_outcome": dict(outcomes),
                    "median_turns": statistics.median(turns) if turns else None,
                    "median_input_tokens": statistics.median(tokens) if tokens else None}
    path = folder / "evaluation" / "run_outcomes.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for version, sets in out["versions"].items():
        v = sets.get("validation")
        if v:
            print(f"{version:20} validation: ends {v['run_end']}, outcomes {v['grading_outcome']}")


if __name__ == "__main__":
    main()
