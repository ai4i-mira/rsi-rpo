import pathlib

results_dir = pathlib.Path("test-results/rpod-batch")
rows = []

for status_file in sorted(results_dir.rglob("status.txt")):
    run_dir = status_file.parent
    label = str(run_dir.relative_to(results_dir)).replace("\\", "/")
    fields = dict(
        line.split("=", 1)
        for line in status_file.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    rows.append(
        (
            label,
            fields.get("is_error", "?"),
            fields.get("total_cost_usd", "?"),
            fields.get("permission_denials", "?"),
            fields.get("transcript_copied", "?"),
        )
    )

lines = [
    "| run | is_error | cost_usd | permission_denials | transcript_copied |",
    "|---|---|---|---|---|",
]
for r in rows:
    lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")

(results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote summary for {len(rows)} runs to {results_dir / 'summary.md'}")
