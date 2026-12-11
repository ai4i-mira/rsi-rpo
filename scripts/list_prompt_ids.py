import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    prompts = json.load(f)

for entry in prompts:
    print(entry["id"])
