"""Tee `claude -p --output-format stream-json --verbose` into per-run log files.

Usage: claude ... | python stream_logger.py <out_dir>

Writes, flushing after every event so progress is visible while the run is live:
  events.jsonl  raw stream events (one JSON object per line)
  actions.log   human-readable, time-stamped action log with running token counts
  result.json   the final `result` event (same fields as --output-format json)
"""
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_events import DENIED_PATTERN, fmt_elapsed, fmt_tokens, outside_path, parse_ts, summarize_tool  # noqa: E402


def main():
    out_dir = pathlib.Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    events_f = open(out_dir / "events.jsonl", "a", encoding="utf-8")
    log_f = open(out_dir / "actions.log", "a", encoding="utf-8")

    started = None
    cwd = None
    msg_usage = {}
    tool_names = {}

    def tokens_now():
        return sum(v[0] for v in msg_usage.values()), sum(v[1] for v in msg_usage.values())

    def log(ts, marker, text):
        stamp = ts.strftime("%H:%M:%S") if ts else "--:--:--"
        elapsed = fmt_elapsed((ts - started).total_seconds()) if ts and started else "--:--"
        tin, tout = tokens_now()
        log_f.write(f"[{stamp} +{elapsed}] [in {fmt_tokens(tin):>6} | out {fmt_tokens(tout):>6}] {marker} {text}\n")
        log_f.flush()

    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            events_f.write(line + "\n")
            events_f.flush()
            continue
        if not e.get("timestamp"):
            # init/result events carry no timestamp; stamp them on arrival.
            e["_received_at"] = datetime.datetime.now().astimezone().isoformat()
            line = json.dumps(e)
        events_f.write(line + "\n")
        events_f.flush()

        ts = parse_ts(e.get("timestamp") or e.get("_received_at"))
        started = started or ts
        etype = e.get("type")
        sub = "  (subagent)" if e.get("parent_tool_use_id") else ""

        if etype == "system" and e.get("subtype") == "init":
            cwd = e.get("cwd")
            log(ts, "#", f"session start  model={e.get('model')}  cwd={cwd}")
            mcp = [s.get("name") if isinstance(s, dict) else str(s) for s in e.get("mcp_servers") or []]
            log(ts, "#", f"isolation  auto-memory={'ON ' + json.dumps(e.get('memory_paths')) if e.get('memory_paths') else 'off'}  mcp={mcp or 'none'}")
            continue

        if etype == "result":
            (out_dir / "result.json").write_text(json.dumps(e, indent=2), encoding="utf-8")
            usage = e.get("usage") or {}
            tin = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            tout = int(usage.get("output_tokens") or 0)
            elapsed = fmt_elapsed((ts - started).total_seconds()) if ts and started else "--:--"
            log_f.write(
                f"[{ts.strftime('%H:%M:%S')} +{elapsed}] # finished  is_error={e.get('is_error')}  "
                f"turns={e.get('num_turns')}  reason={e.get('terminal_reason')}  "
                f"tokens in={fmt_tokens(tin)} out={fmt_tokens(tout)} (final)\n"
            )
            log_f.flush()
            continue

        msg = e.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content") if isinstance(msg.get("content"), list) else []

        if etype == "assistant":
            usage = msg.get("usage") or {}
            if usage and msg.get("id"):
                prompt_side = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                prev = msg_usage.get(msg["id"], (0, 0))
                msg_usage[msg["id"]] = (max(prev[0], prompt_side), max(prev[1], int(usage.get("output_tokens") or 0)))
            for c in content:
                if c.get("type") == "tool_use":
                    tool_names[c.get("id")] = c.get("name")
                    flag = "  [OUTSIDE WORKTREE]" if outside_path(c.get("input"), cwd) else ""
                    log(ts, ">", f"{c.get('name')}: {summarize_tool(c.get('name'), c.get('input'), cwd)}{sub}{flag}")
                elif c.get("type") == "text" and str(c.get("text", "")).strip() and not sub:
                    log(ts, "~", " ".join(c["text"].split())[:220])
        elif etype == "user":
            for c in content:
                if c.get("type") == "tool_result" and c.get("is_error"):
                    body = c.get("content")
                    body = body if isinstance(body, str) else json.dumps(body)
                    what = "BLOCKED by isolation fence" if DENIED_PATTERN.search(str(body)) else "failed"
                    log(ts, "!", f"{tool_names.get(c.get('tool_use_id'), 'tool')} {what}: {' '.join(str(body).split())[:200]}{sub}")

    events_f.close()
    log_f.close()


if __name__ == "__main__":
    main()
