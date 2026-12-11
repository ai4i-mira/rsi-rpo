"""Generate derived manuscript results from synchronized scores and saved run records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[2] / "rsi/results/"
DATA = ROOT / "paper/data"          # cost.json (training tokens per configuration, from cost_numbers.py)
PAPER = ROOT / "paper"              # the Overleaf clone: results/ in, data/results_metrics.tex out

# OpenAI list prices, USD per million tokens (input, cached input, output), accessed 25 Nov 2026
# (developers.openai.com/api/docs/pricing, standard tier, short context; same values on openai.com/index/introducing-gpt-6-1-sol/). Used only for estimated costs.
PRICES = {"luna": (0.10, 0.01, 0.50), "sol": (2.00, 0.10, 10.00)}


def list_price_usd(model, t):
    p_in, p_cached, p_out = PRICES[model]
    return ((t["input"] - t["cached_input"]) * p_in + t["cached_input"] * p_cached + t["output"] * p_out) / 1e6


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def store_success_rates(metrics, key, runs, size):
    rate = 100 / size
    average = sum(runs) / len(runs) * rate
    metrics[f"{key}-rate"] = f"{average:.1f}"
    metrics[f"{key}-rate-range"] = (
        rf"{average:.1f}\,{{\scriptsize[{min(runs) * rate:.1f}--{max(runs) * rate:.1f}]}}"
    )


def main():
    data = load(PAPER / "results/results.json")
    results = {(r["executor"], r["condition"], r["set"], r["version"]): r for r in data["rows"]}
    costs = load(DATA / "cost.json")
    metrics = {}

    pairings = {
        "haiku": ("gated", "direct", "memory"),
        "luna": ("gated", "direct", "memory"),
        "qwen": ("gated", "direct", "memory"),
    }
    reported = {executor: list(conditions) for executor, conditions in pairings.items()}
    reported["luna"].append("direct_reworded")

    # One initial-skill baseline per executor and set, chosen among the distinct evaluations of the initial skill
    # in the reported configurations. Evaluation jobs that reuse the same initial-skill evaluation copy its run
    # list (sometimes only its first run), so a run list equal to, or a prefix of, another one is the same evaluation.
    baseline = {}
    for executor, conditions in reported.items():
        for split in ("validation", "test_improvement", "test_retention"):
            lists = sorted({tuple(results[executor, c, split, "start"]["runs"]) for c in conditions}, key=len, reverse=True)
            distinct = []
            for runs in lists:
                if not any(kept[:len(runs)] == runs for kept in distinct):
                    distinct.append(runs)
            # Baseline: the first evaluation of the initial skill, the one made with the gated (gated) run and reused by
            # the other runs of that executor (experiments_update.md); later reruns are not used.
            first = tuple(results[executor, "gated", split, "start"]["runs"])
            pooled = list(next(runs for runs in distinct if runs[:len(first)] == first))
            mean = sum(pooled) / len(pooled)
            baseline[executor, split] = mean
            size = results[executor, "gated", split, "start"]["of"]
            store_success_rates(metrics, f"initial-{executor}-{split}", pooled, size)
            metrics[f"initial-{executor}-{split}-mean"] = f"{mean:.1f}"
            metrics[f"initial-{executor}-{split}-n"] = str(len(pooled))
            metrics[f"initial-{executor}-{split}"] = (
                rf"{mean:.1f}\,{{\scriptsize[{min(pooled)}--{max(pooled)}]}}")

    def relative_gain(executor, condition):
        after = results[executor, condition, "test_improvement", "s0-validation-best"]
        before = baseline[executor, "test_improvement"]
        return 100 * (after["total"] / len(after["runs"]) - before) / before
    gains = []
    above_initial = 0
    final_selected = 0
    for executor, procedures in pairings.items():
        for condition in procedures:
            gains.append(relative_gain(executor, condition))
            end = results[executor, condition, "validation", "s0-epoch3"]
            above_initial += end["total"] / len(end["runs"]) > baseline[executor, "validation"]
            final_selected += end["selected"]
            t = costs[f"{executor}-{condition}"]
            assert t["runs"] == t["runs_with_tokens"] and t["steps"] == 12
            metrics[f"{executor}-{condition}-tokens-M"] = f"{(t['input'] + t['output']) / 1e6:,.1f}"

    # Claude Haiku 5.5 with the initial skill on the 50 PLUTO requests, one run each (benchmark motivation).
    # A run left for manual review counts as not solved.
    pluto_file = Path(__file__).resolve().parents[2] / "test-results/grading/haiku50-20261101-181634/graded.json"
    if pluto_file.exists():  # raw grading, not released
        pluto = load(pluto_file)["runs"]
        metrics["pluto-n"] = str(len(pluto))
        metrics["pluto-haiku-pass"] = str(sum(r["outcome"] == "pass" for r in pluto))
        metrics["pluto-haiku-fail"] = str(sum(r["outcome"] != "pass" for r in pluto))

    # Speed of improvement: configurations above the initial skill on validation after the first epoch.
    metrics["epoch1-above-initial"] = str(sum(
        results[e, c, "validation", "s0-epoch1"]["total"] / len(results[e, c, "validation", "s0-epoch1"]["runs"])
        > baseline[e, "validation"] for e, cs in pairings.items() for c in cs))

    # Gated vs direct: training runs (batches plus probe reruns) and learned rules at the end of training
    # (train.json, last step).
    gated_runs = [costs[f"{e}-gated"]["runs"] for e in pairings]
    direct_runs = {costs[f"{e}-direct"]["runs"] for e in pairings}
    assert len(direct_runs) == 1
    metrics["gated-runs-min"] = str(min(gated_runs))
    metrics["gated-runs-max"] = str(max(gated_runs))
    metrics["direct-runs"] = str(direct_runs.pop())
    for version, condition in (("gated", "gated"), ("direct", "direct")):
        rules = [load(REPO / e / condition / "seed-0/train.json")["steps"][-1]["learned_rules"] for e in pairings]
        for executor, count in zip(pairings, rules):
            metrics[f"{executor}-{condition}-final-rules"] = str(count)
            if condition == "gated":
                metrics[f"{executor}-{condition}-training-runs"] = str(costs[f"{executor}-{condition}"]["runs"])
        metrics[f"{version}-final-rules-min"] = str(min(rules))
        metrics[f"{version}-final-rules-max"] = str(max(rules))

    for executor in ("haiku", "luna", "qwen"):
        gated = costs[f"{executor}-gated"]
        direct = costs[f"{executor}-direct"]
        ratio = (gated["input"] + gated["output"]) / (direct["input"] + direct["output"])
        if executor == "qwen":
            metrics["qwen-gated-direct-token-ratio"] = f"{ratio:.1f}"
        else:
            metrics[f"{executor}-direct-token-reduction"] = f"{100 * (1 - 1 / ratio):.0f}"

    improver = data["improver_tokens"]
    tokens = data["tokens"]

    # Improver share of training tokens, in one unit wherever possible: tokens WITHOUT cached input (non-cached input
    # + output). The Codex (Sol) improver reports only that unit (Codex "tokens used" = codex-rs blended_total); for
    # Claude improvers the cache reads are subtracted per step from improver_tokens.json; executors subtract their
    # cached input (tokens.json). Qwen runs on Pi, which reports no cached input for the executor, so the Qwen rows
    # stay in total tokens (cache included on both sides) and are not comparable with the other rows.
    def executor_training_tokens(executor, condition):
        t = costs[f"{executor}-{condition}"]
        total = t["input"] + t["output"]
        if executor == "qwen":
            return total
        parts = tokens[f"{executor}/{condition}"]
        used = ["train_steps"] + (["train_gate"] if t["probe_runs"] else [])
        assert sum(parts[p]["input"] for p in used) == t["input"], (executor, condition)
        return total - sum(parts[p]["cached_input"] for p in used)

    def improver_tokens(executor, condition):
        imp = load(REPO / executor / condition / "improver_tokens.json")
        steps = [s for s in imp["steps"].values() if s and "total" in s]
        total = sum(s["total"] for s in steps)
        if executor == "qwen" or all(s["kind"] == "codex_total" for s in steps):
            return total
        assert all(s["kind"].startswith("claude") for s in steps), (executor, condition)
        return total - sum(s["cache_read_input_tokens"] for s in steps)

    shares = []
    for condition in pairings["luna"]:
        assert improver[f"luna/{condition}"]["steps_measured"] == 12
        imp_t = improver_tokens("luna", condition)
        shares.append(100 * imp_t / (executor_training_tokens("luna", condition) + imp_t))
    metrics["luna-improver-share-max"] = f"{max(shares):.2f}"

    # A step with no failed run has no improver call (improver_tokens.json marks it "skipped"), so fewer than 12
    # calls is not missing data.
    all_shares = []
    breakdown = {}  # training tokens without cache reads, for the token figure (results_figures.py)
    for executor, procedures in pairings.items():
        for condition in procedures:
            imp = improver[f"{executor}/{condition}"]
            imp_t = improver_tokens(executor, condition)
            share = 100 * imp_t / (executor_training_tokens(executor, condition) + imp_t)
            breakdown[f"{executor}-{condition}"] = {"executor": executor_training_tokens(executor, condition),
                                                    "improver": imp_t, "share": share}
            all_shares.append(share)
            metrics[f"{executor}-{condition}-improver-share"] = f"{share:.1f}"
            metrics[f"{executor}-{condition}-improver-steps"] = str(imp["steps_measured"])
            metrics[f"{executor}-{condition}-improver-k-per-step"] = f"{imp['mean_per_step'] / 1e3:.0f}"
    metrics["improver-share-max"] = f"{max(all_shares):.1f}"

    # Comparison with larger executors (Direct). The improver's training use of the larger model, expressed as the
    # number of hard-test requests that model handles with the same tokens, in the same unit on both sides:
    # Sonnet improver (cached input included) / Sonnet per-run total; Sol improver (Codex: non-cached input + output)
    # / Sol per-run total without cached input.
    sonnet_hard = tokens["sonnet/initial_skill"]["test"]["initial_skill"]["test_improvement"]
    sol_hard = tokens["sol/initial_skill"]["test"]["initial_skill"]["test_improvement"]
    luna_best_hard = tokens["luna/direct"]["test"]["s0-validation-best"]["test_improvement"]
    # One unit for both families, tokens without cache reads, the only unit the Codex (Sol) improver reports: the
    # Sonnet improver's cache reads are subtracted (improver_tokens above) and compared with Sonnet's per-run tokens
    # without cached input.
    metrics["haiku-direct-improver-sonnet-requests"] = (
        f"{improver_tokens('haiku', 'direct') / sonnet_hard['per_run']['total_without_cached']:.0f}")
    metrics["luna-direct-improver-sol-requests"] = (
        f"{improver['luna/direct']['total_measured'] / sol_hard['per_run']['total_without_cached']:.0f}")
    # Estimated cost of the whole hard test (105 runs) at OpenAI list prices; Claude costs are measured (numbers.tex).
    metrics["luna-direct-test_improvement-best-usd-est"] = f"{list_price_usd('luna', luna_best_hard):.1f}"
    metrics["sol-test_improvement-usd-est"] = f"{list_price_usd('sol', sol_hard):.1f}"
    luna_start_hard = tokens["luna/direct"]["test"]["start"]["test_improvement"]
    metrics["luna-direct-test_improvement-start-usd-est"] = f"{list_price_usd('luna', luna_start_hard):.1f}"
    metrics["sol-luna-price-ratio"] = f"{PRICES['sol'][0] / PRICES['luna'][0]:.0f}"

    # How Qwen memory's validation runs ended, epoch 2 vs epoch 3 (run_outcomes.json, from run_outcomes.py).
    outcomes = load(REPO / "qwen/memory/evaluation/run_outcomes.json")["versions"]
    for epoch in (2, 3):
        v = outcomes[f"s0-epoch{epoch}"]["validation"]
        metrics[f"qwen-memory-epoch{epoch}-timeouts"] = str(v["run_end"].get("timeout", 0))
        metrics[f"qwen-memory-epoch{epoch}-no-trajectory"] = str(v["grading_outcome"].get("no_trajectory", 0))
        metrics[f"qwen-memory-epoch{epoch}-runs"] = str(sum(v["run_end"].values()))

    # Reliability on the hard test: configurations whose worst repetition after training beats the best repetition of
    # the initial-skill baseline, and pass rates (% of the hard requests) before and after.
    baseline_runs = {}
    for executor in pairings:
        first = tuple(results[executor, "gated", "test_improvement", "start"]["runs"])
        baseline_runs[executor] = first
        metrics[f"initial-{executor}-test_improvement-pct"] = f"{100 * baseline[executor, 'test_improvement'] / 35:.0f}"
    worst_above_best = 0
    for executor, procedures in pairings.items():
        for condition in procedures:
            after = results[executor, condition, "test_improvement", "s0-validation-best"]
            worst_above_best += min(after["runs"]) > max(baseline_runs[executor])
            metrics[f"{executor}-{condition}-test_improvement-pct"] = (
                f"{100 * after['total'] / len(after['runs']) / after['of']:.0f}")
    metrics["hard-worst-above-best"] = str(worst_above_best)
    metrics["configurations"] = str(sum(len(p) for p in pairings.values()))

    qwen_gated = results["qwen", "gated", "test_improvement", "s0-validation-best"]
    qwen_direct = results["qwen", "direct", "test_improvement", "s0-validation-best"]
    metrics.update({
        "hard-gain-min": f"{min(gains):.1f}",
        "hard-gain-max": f"{max(gains):.1f}",
        "final-above-initial": str(above_initial),
        "final-selected": str(final_selected),
        "qwen-gated-direct-hard-difference": f"{(qwen_gated['total'] - qwen_direct['total']) / len(qwen_direct['runs']):.1f}",
        "luna-base-gain": f"{relative_gain('luna', 'direct'):.1f}",
        "luna-variant-gain": f"{relative_gain('luna', 'direct_reworded'):.1f}",
    })
    difficulty = REPO / "qwen/direct_reworded/evaluation"
    repetitions = (1, 2, 3, 5, 6)
    totals = {"originals": 0, "variants": 0}
    sample_sizes = {"originals": 0, "variants": 0}
    per_run = {"originals": [], "variants": []}  # success rate of each repetition, for the appendix table
    for run in repetitions:
        for sample, row in load(difficulty / f"difficulty-r{run}.json")["sets"].items():
            totals[sample] += row["passes"]
            sample_sizes[sample] += row["of"]
            per_run[sample].append(100 * row["passes"] / row["of"])
    assert sample_sizes["originals"] == sample_sizes["variants"]
    metrics.update({
        "difficulty-base-total": str(totals["originals"]),
        "difficulty-variant-total": str(totals["variants"]),
        "difficulty-attempts": str(sample_sizes["originals"]),
    })
    metrics["difficulty-repetitions"] = str(len(repetitions))
    for sample in totals:
        metrics[f"difficulty-{sample}-pct"] = f"{100 * totals[sample] / sample_sizes[sample]:.1f}"
        metrics[f"difficulty-{sample}-min"] = f"{min(per_run[sample]):.1f}"
        metrics[f"difficulty-{sample}-max"] = f"{max(per_run[sample]):.1f}"
    for executor in pairings:
        for condition in ("direct", "direct_reworded"):
            selected, = (r for r in data["rows"] if r["executor"] == executor
                         and r["condition"] == condition and r["set"] == "validation" and r["selected"])
            for split in ("validation", "test_improvement", "test_retention"):
                row = selected if split == "validation" else results[executor, condition, split, "s0-validation-best"]
                rate = 100 * row["total"] / (len(row["runs"]) * row["of"])
                metrics[f"{executor}-{condition}-{split}-rate"] = f"{rate:.1f}"
                metrics[f"initial-{executor}-{split}-rate"] = f"{100 * baseline[executor, split] / row['of']:.1f}"
    for (executor, condition, split, version), row in results.items():
        is_reported = (condition in pairings.get(executor, ())
                       and (version in {"s0-epoch1", "s0-epoch2", "s0-epoch3"}
                            or version == "s0-validation-best"))
        is_larger = executor in {"sonnet", "sol"} and split == "test_improvement" and version == "initial_skill"
        if is_reported or is_larger or (executor == "qwen" and condition == "direct_qwen_improver" and version == "s0-validation-best"):
            key_version = "best" if version == "s0-validation-best" else version
            key = f"{executor}-{condition}-{split}-{key_version}"
            store_success_rates(metrics, key, row["runs"], row["of"])
    lines = [
        "% Generated by results_metrics.py. Do not edit by hand.",
        r"\providecommand{\metric}[1]{\ifcsname metric@#1\endcsname\csname metric@#1\endcsname\else\textbf{??#1}\fi}",
    ]
    lines.extend(rf"\expandafter\def\csname metric@{key}\endcsname{{{value}}}" for key, value in metrics.items())
    (PAPER / "data/results_metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (PAPER / "data/token_breakdown.json").write_text(json.dumps(breakdown, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
