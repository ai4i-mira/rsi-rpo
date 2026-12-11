import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    prompts = json.load(f)

run_id = sys.argv[2]
for entry in prompts:
    if entry["id"] == run_id:
        sys.stdout.write(entry["prompt"])
        sys.exit(0)

sys.stderr.write(f"id not found: {run_id}\n")
sys.exit(1)
