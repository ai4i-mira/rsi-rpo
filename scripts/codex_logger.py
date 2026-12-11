"""Read `codex exec --json` events from stdin and write the same files as stream_logger.py does for Claude.

  codex exec --json ... | python scripts/codex_logger.py <out_dir> <last_message_file>

  events.jsonl  raw events (one JSON object per line)
  actions.log   time-stamped commands and messages, with running token counts
  result.json   the fields extract_status.py reads: result (the final message), is_error, num_turns, terminal_reason,
                usage, duration_ms, session_id
"""
import json, pathlib, sys, time

out_dir = pathlib.Path(sys.argv[1])
last_message = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
start = time.time()
usage = {"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
state = {"turns": 0, "error": None, "thread": None, "message": ""}

with open(out_dir / "events.jsonl", "a", encoding="utf-8") as events, open(out_dir / "actions.log", "a", encoding="utf-8") as log:
    def note(marker, text):
        stamp = time.strftime("%H:%M:%S")
        elapsed = int(time.time() - start)
        tokens = f"[in {usage['input_tokens'] / 1000:5.1f}K | out {usage['output_tokens']:6d}]"
        log.write(f"[{stamp} +{elapsed // 60:02d}:{elapsed % 60:02d}] {tokens} {marker} {text}\n")
        log.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        events.write(line + "\n")
        events.flush()
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind, item = e.get("type"), e.get("item") or {}
        if kind == "thread.started":
            state["thread"] = e.get("thread_id")
        elif kind == "turn.completed":
            u = e.get("usage") or {}
            usage["input_tokens"] += int(u.get("input_tokens") or 0)
            usage["cache_read_input_tokens"] += 0  # cached tokens are already part of input_tokens
            usage["output_tokens"] += int(u.get("output_tokens") or 0)
            # Tells run-rpod-batch.sh that the agent is done: Codex sometimes stays alive afterwards.
            (out_dir / ".codex_turn_completed").touch()
            break
        elif kind in ("turn.failed", "error"):
            err = e.get("error") or {}
            state["error"] = err.get("message") if isinstance(err, dict) else (e.get("message") or str(err))
            note("!", f"error: {state['error']}")
            if kind == "turn.failed":
                break
        elif kind == "item.completed":
            if item.get("type") == "agent_message":
                state["turns"] += 1
                state["message"] = item.get("text", "")
                note("~", state["message"].replace("\n", " ")[:300])
            elif item.get("type") == "command_execution":
                note(">", f"{item.get('command', '')[-200:]} (exit {item.get('exit_code')})")
            elif item.get("type") == "file_change":
                note(">", "edit: " + ", ".join(c.get("path", "") for c in item.get("changes", [])))

message = state["message"]
if last_message and last_message.exists():
    message = last_message.read_text(encoding="utf-8", errors="replace") or message
if not message and not state["error"]:
    state["error"] = "codex produced no message (see stderr.log)"
result = {"type": "result", "result": message, "is_error": bool(state["error"]), "num_turns": state["turns"],
          "terminal_reason": "error" if state["error"] else "completed", "error": state["error"], "usage": usage,
          "duration_ms": int((time.time() - start) * 1000), "session_id": None, "codex_thread_id": state["thread"],
          "total_cost_usd": None, "permission_denials": []}
(out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
