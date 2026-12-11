import json
import pathlib
import shutil
import sys

out_dir = pathlib.Path(sys.argv[1])
exit_code = sys.argv[2]
result_path = out_dir / "result.json"

status_lines = [f"exit_code={exit_code}"]
data = None

if result_path.exists() and result_path.stat().st_size > 0:
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        status_lines.append("result_json_parse_error=true")

if data:
    status_lines.append(f"is_error={data.get('is_error')}")
    status_lines.append(f"total_cost_usd={data.get('total_cost_usd')}")
    status_lines.append(f"num_turns={data.get('num_turns')}")
    status_lines.append(f"terminal_reason={data.get('terminal_reason')}")
    status_lines.append(f"permission_denials={len(data.get('permission_denials') or [])}")
    usage = data.get("usage") or {}
    input_tokens = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    status_lines.append(f"input_tokens={input_tokens}")
    status_lines.append(f"output_tokens={int(usage.get('output_tokens') or 0)}")
    status_lines.append(f"duration_ms={data.get('duration_ms')}")
    session_id = data.get("session_id")
    if session_id:
        status_lines.append(f"session_id={session_id}")
        home = pathlib.Path.home()
        matches = list((home / ".claude" / "projects").glob(f"*/{session_id}.jsonl"))
        if matches:
            shutil.copy(matches[0], out_dir / "transcript.jsonl")
            status_lines.append("transcript_copied=true")
        else:
            status_lines.append("transcript_copied=false")
else:
    status_lines.append("result_json_missing_or_empty=true")

(out_dir / "status.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
