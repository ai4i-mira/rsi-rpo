"""Adapt Pi 1.5 JSON events to the batch runner's result.json contract."""
import json
import pathlib
import sys


def read_result(events, cli_exit, expected_model):
    final = {}
    settled = False
    malformed = False
    turns = 0
    usage = {"input_tokens": 0, "output_tokens": 0}
    reads, completed_reads = {}, set()
    for line in events:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed = True
            continue
        if not isinstance(event, dict):
            malformed = True
            continue
        kind = event.get("type")
        if kind == "agent_start":
            settled = False
        elif kind == "agent_settled":
            settled = event.get("aborted") is False
        elif kind == "message_end":
            message = event.get("message") or {}
            if message.get("role") != "assistant":
                continue
            final = message
            turns += 1
            tokens = message.get("usage") or {}
            usage["input_tokens"] += sum(tokens.get(k, 0) for k in ("input", "cacheRead", "cacheWrite"))
            usage["output_tokens"] += tokens.get("output", 0)
        elif kind == "tool_execution_start" and event.get("toolName") == "read":
            reads[event["toolCallId"]] = (event.get("args") or {}).get("path")
        elif kind == "tool_execution_end" and event.get("isError") is False:
            if read_path := reads.get(event.get("toolCallId")):
                completed_reads.add(str(pathlib.PurePosixPath(read_path)))

    reason = final.get("stopReason")
    answer = "\n".join(part["text"] for part in final.get("content", []) if part.get("type") == "text")
    # A run that reached its time limit (timeout exits 124) is the agent's failure, graded like any unfinished run;
    # only other launcher exits are infrastructure errors, which stop the batch and run again.
    if cli_exit == 124:
        error = None
    elif cli_exit:
        error = f"Pi launcher exited {cli_exit}; see stderr.log"
    elif malformed:
        error = "Malformed Pi JSON stream"
    elif reason == "length":
        # The conversation filled the model's context: the agent's failure, graded like a timeout.
        error = None
    elif not settled or reason != "stop" or not answer.strip():
        error = final.get("errorMessage") or f"Incomplete Pi turn (stopReason={reason!r})"
    elif final.get("model") != expected_model:
        error = f"Pi reported model {final.get('model')!r}, expected {expected_model!r}"
    else:
        error = None
    return {"type": "result", "result": answer, "is_error": bool(error), "error": error,
            "terminal_reason": "error" if error else "timeout" if cli_exit == 124 else
                               "context_limit" if reason == "length" else "completed", "num_turns": turns,
            "usage": usage, "model": final.get("model"), "read_paths": sorted(completed_reads)}


def main(out, cli_exit, expected_model):
    with (out / "events.jsonl").open(encoding="utf-8", errors="replace") as events:
        result = read_result(events, cli_exit, expected_model)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return cli_exit or int(result["is_error"])


if __name__ == "__main__":
    raise SystemExit(main(pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]))
