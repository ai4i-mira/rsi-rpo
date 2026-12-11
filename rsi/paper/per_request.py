"""Per-request analysis of the held-out tests (read-only on the experiment repository).

For each executor and version: how many test requests passed more often, less often or equally often after training
(passes out of three repetitions), and the hard-test passes grouped by constraint kind.
Baseline: the first evaluation of the initial skill for each executor (the gated run's start), as in results_metrics.py.

Usage: python scripts/per_request.py
"""
import collections
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2] / "rsi"
RES = REPO / "results"
PROMPTS = REPO / "requests/split_v2"
CONFIGS = {"haiku": ["gated", "direct", "memory"], "luna": ["gated", "direct", "memory"], "qwen": ["gated", "direct", "memory"]}
NAMES = {"gated": "gated", "direct": "direct", "memory": "memory", "memory": "memory"}


def summary(executor, cond):
    return json.load(open(RES / executor / cond / "evaluation/summary.json"))


def prompts(executor, cond, split, version):
    return summary(executor, cond)["sets"][split][version]["prompts"]


mapping = {p["id"]: p for p in json.load(open(PROMPTS / "mapping.json"))["prompts"]}


def kinds(pid):
    out = []
    for c in mapping[pid]["constraints"]:
        out.append(c["params"].get("kind") if c["type"] == "T10" else c["type"])
    return sorted(set(out))


result = {"changes": {}, "by_kind": {}}
for executor, conds in CONFIGS.items():
    for split in ("test_improvement", "test_retention"):
        base = prompts(executor, "gated", split, "start")
        for cond in conds:
            after = prompts(executor, cond, split, "s0-validation-best")
            assert set(after) == set(base), (executor, cond, split)
            more = sorted(p for p in base if after[p] > base[p])
            less = sorted(p for p in base if after[p] < base[p])
            lost = sorted(p for p in base if base[p] == 3 and after[p] < 3)
            key = f"{executor}-{NAMES[cond]}-{split}"
            result["changes"][key] = {"more": len(more), "less": len(less), "equal": len(base) - len(more) - len(less),
                                      "less_ids": less, "always_before_not_after": lost,
                                      "net_passes": sum(after.values()) - sum(base.values())}
            print(f"{key:28s} more {len(more):2d}  less {len(less):2d}  equal {len(base)-len(more)-len(less):2d}"
                  f"  net {sum(after.values()) - sum(base.values()):+3d}  less: {' '.join(less)}")
    # constraint kinds on the hard test, direct version
    base = prompts(executor, "gated", "test_improvement", "start")
    after = prompts(executor, "direct", "test_improvement", "s0-validation-best")
    table = collections.defaultdict(lambda: [0, 0, 0])
    for p in base:
        for k in kinds(p):
            table[k][0] += 1
            table[k][1] += base[p]
            table[k][2] += after[p]
    result["by_kind"][executor] = {k: {"requests": v[0], "before": v[1], "after": v[2], "of": 3 * v[0]}
                                   for k, v in table.items()}

print("\nHard test, direct version, passes by constraint kind (before -> after, of 3 x requests)")
allk = sorted({k for e in result["by_kind"].values() for k in e})
print(f"{'kind':24s} {'n':>3s}  " + "  ".join(f"{e:>13s}" for e in CONFIGS))
for k in allk:
    row = [result["by_kind"][e].get(k) for e in CONFIGS]
    n = next(r["requests"] for r in row if r)
    print(f"{k:24s} {n:3d}  " + "  ".join(f"{r['before']:>5d} -> {r['after']:<5d}" for r in row))

out = pathlib.Path(__file__).resolve().parents[1] / "paper/data/per_request.json"
json.dump(result, open(out, "w"), indent=1)
