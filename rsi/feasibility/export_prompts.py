"""Write batch prompts file(s) from a mapping: only id and prompt text.

The constraint types, goals and parameters stay here, outside anything the test agents see.

Usage:
    python export_prompts.py                       # prompt_constraints.json -> rsi/requests/prompts_campaign50.json
    python export_prompts.py OUT                   # same mapping, another output path
    python export_prompts.py --mapping prompt_constraints_tiers.json --out ../prompts/prompts_tiers.json --split

--split also writes one file per id prefix next to OUT (A -> prompts_tier1.json, B -> prompts_tier2.json,
C -> prompts_tier3.json, D -> prompts_t10.json), so a set can be run as its own batch:
    PROMPTS_FILE=rsi/requests/prompts_tier1.json ./scripts/run-rpod-batch.sh
Grade a batch of these with the same mapping:
    FEAS_MAPPING=rsi/feasibility/prompt_constraints_tiers.json python rsi/grader/grade.py <batch>
"""
import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PROMPTS_DIR = HERE.parents[1] / "rsi" / "requests"
SPLIT_NAMES = {"A": "prompts_tier1.json", "B": "prompts_tier2.json", "C": "prompts_tier3.json", "D": "prompts_t10.json"}


def write(path, prompts):
    path.write_text(json.dumps([{"id": p["id"], "prompt": p["prompt"]} for p in prompts], indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(prompts)} prompts to {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_pos", nargs="?", help="output path (positional form)")
    ap.add_argument("--mapping", default=str(HERE / "prompt_constraints.json"))
    ap.add_argument("--out", help="output path (default rsi/requests/prompts_campaign50.json)")
    ap.add_argument("--split", action="store_true", help="also write one file per id prefix (A/B/C/D)")
    a = ap.parse_args()
    out = pathlib.Path(a.out or a.out_pos or PROMPTS_DIR / "prompts_campaign50.json")
    prompts = json.loads(pathlib.Path(a.mapping).read_text(encoding="utf-8"))["prompts"]
    write(out, prompts)
    if a.split:
        for prefix, name in SPLIT_NAMES.items():
            subset = [p for p in prompts if p["id"].startswith(prefix)]
            if subset:
                write(out.parent / name, subset)


if __name__ == "__main__":
    main()
