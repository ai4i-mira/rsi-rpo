"""Run the improver once in a folder of its own and read back its candidate edits.

The improver is replaceable. By default it is `claude -p` with IMPROVER_MODEL (default sonnet); an IMPROVER_MODEL that
starts with gpt- runs through `codex exec` instead. To use another agent,
set IMPROVER_CMD to a shell command with {prompt_file} and {model} in it; it runs in the working folder and must
write candidates.json there, for example:
    IMPROVER_CMD='my-agent --model {model} --prompt-file {prompt_file}'
With a custom command, the fence below does not apply: that command has to keep the agent inside the folder.

The working folder holds only the skill, the procedure and the report (and rules.md with "memory"), outside the repository. The Claude improver
has no shell and no git, so it cannot see rsi/, the judge, other runs or the history. FRAME is fixed here so
that approach C, which may rewrite IMPROVER.md, cannot change it.
"""
import io, json, os, pathlib, re, shutil, subprocess, sys, tarfile, time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import isolation_settings as iso  # noqa: E402
import quota_retry as Q  # noqa: E402
from pi_logger import read_result as read_pi_result  # noqa: E402

SKILL = ".claude/skills/rpod-constraint-integration"
MODEL = os.environ.get("IMPROVER_MODEL", "sonnet")
BASE = pathlib.Path(os.environ.get("IMPROVER_BASE", pathlib.Path.home() / "rpod-si"))
WORKTREES = pathlib.Path(os.environ.get("WORKTREE_BASE", pathlib.Path.home() / "rpod-wt"))
FRAME = """Follow the procedure in IMPROVER.md, in this folder, and propose {k} candidate edits.
A judge that is independent of the agent and hidden from you gave the verdicts in report.md. When the agent's own
verdict differs from the judge's, the agent's checks were wrong or incomplete.
Work only in this folder. Write candidates.json here and finish."""


def prepare(name, ref, procedure, report_text, extra=None):
    """Create the working folder: the skill as of a git ref, the procedure, the report, and extra files (name: text),
    such as rules.md with "memory"."""
    folder = BASE / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", ref, SKILL], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(folder)  # our own repository's archive
    shutil.move(str(folder / SKILL), str(folder / "skill"))
    shutil.rmtree(folder / ".claude")
    shutil.copy(pathlib.Path(procedure) / "IMPROVER.md", folder / "IMPROVER.md")
    (folder / "report.md").write_text(report_text, encoding="utf-8")
    for file, text in (extra or {}).items():
        (folder / file).write_text(text, encoding="utf-8")
    return folder


def _claude(folder, prompt):
    settings = folder.parent / f"{folder.name}.settings.json"
    deny = [f"{t}({iso.rule_root(d)}/**)" for d in iso.blocked_dirs(folder, WORKTREES, [str(REPO)]) for t in iso.TOOLS]
    settings.write_text(json.dumps({"autoMemoryEnabled": False, "permissions": {"deny": deny}}), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY")}
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    cmd = [shutil.which("claude") or "claude", "-p", prompt, "--model", MODEL, "--dangerously-skip-permissions",
           "--disallowedTools", "Bash", "PowerShell", "WebFetch", "WebSearch", "Agent", "Task",
           "--setting-sources", "project,local", "--settings", str(settings), "--strict-mcp-config", "--output-format", "json"]
    done = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # JSON output names the models actually used: a user's settings or environment can remap a model name.
    try:
        out = json.loads(done.stdout)
    except ValueError:
        return done
    used = sorted(out.get("modelUsage") or {})
    done.stdout = f"{out.get('result', '')}\n--- models used: {', '.join(used)}"
    # Token use, read back by improver_tokens.py (the log keeps no other trace of it).
    done.stdout += "\n--- usage: " + json.dumps({"usage": out.get("usage"), "total_cost_usd": out.get("total_cost_usd")})
    # A quota response can omit modelUsage. Record it before the model check;
    # actual non-quota model mismatches still fail exactly as before.
    if Q.enabled() and (message := Q.result_quota(out)):
        done.quota_message = message
        return done
    if MODEL.startswith("claude-") and MODEL not in used:
        raise RuntimeError(f"the improver ran on {', '.join(used) or 'an unknown model'}, not {MODEL}")
    return done


def _codex(folder, prompt):
    """No shell: prepared-input reads and candidates.json writes through a scoped MCP."""
    folder = pathlib.Path(folder).resolve()
    env = dict(os.environ)
    settings = iso.codex_overrides(folder, WORKTREES, [str(REPO)]) + [
        'features.shell_tool=false', 'mcp_servers.rpod_files.command=' + json.dumps(sys.executable),
        'mcp_servers.rpod_files.args=' + json.dumps([str(HERE / 'improver_files.py'), str(folder)]),
        'mcp_servers.rpod_files.required=true', 'mcp_servers.rpod_files.default_tools_approval_mode="approve"']
    (folder.parent / f"{folder.name}.permissions.txt").write_text('\n'.join(settings), encoding="utf-8")
    executable = pathlib.Path(shutil.which("codex") or "codex")
    npm_entry = executable.parent / 'node_modules/@openai/codex/bin/codex.js'
    # Bypass cmd.exe's extra parsing for npm installs on Windows.
    launch = [shutil.which('node') or 'node', str(npm_entry)] if executable.suffix.lower() == '.cmd' and npm_entry.exists() else [str(executable)]
    cmd = [*launch, "exec", "-m", MODEL, "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
           "--ignore-rules", "--strict-config", *[v for entry in settings for v in ('-c', entry)],
           "-c", f"shell_environment_policy.set.GIT_DIR='{folder / '.git-disabled'}'",
           "-C", str(folder), '-']
    # Codex can stay alive after it has finished; the timeout stops it, and run() still reads candidates.json if written.
    limit = int(os.environ.get("IMPROVER_TIMEOUT_SECS", 1800))
    try:
        return subprocess.run(cmd, cwd=folder, env=env, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=limit)
    except subprocess.TimeoutExpired as e:
        text = lambda b: (b.decode("utf-8", "replace") if isinstance(b, bytes) else b) or ""
        return subprocess.CompletedProcess(cmd, 124, text(e.stdout), text(e.stderr) + f"\nstopped after {limit} s")


def _custom(folder, prompt, template):
    prompt_file = folder.parent / f"{folder.name}.prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")
    cmd = template.format(prompt_file=prompt_file.as_posix(), model=MODEL)
    return subprocess.run(cmd, cwd=folder, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _json_list(text):
    """The answer as plain JSON, or else its last fenced JSON list (Qwen explains first, then gives a ```json block)."""
    for candidate in [text.strip(), *reversed(re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.S))]:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    raise ValueError("no JSON list in the answer")


def _pi(folder, k):
    """Read-only improver. Only the trusted host writes the validated candidate list."""
    launcher = pathlib.Path(os.environ.get("RPOD_PI_SANDBOX", ""))
    if not (launcher.is_absolute() and launcher.is_file() and os.access(launcher, os.X_OK)):
        raise ValueError("Pi requires an absolute executable RPOD_PI_SANDBOX")
    prompt = FRAME.format(k=k).rsplit("\n", 1)[0]
    prompt += ("\nReturn the candidate list as plain JSON in your final response. "
               "Use [] if no edit is warranted.")
    memory = (folder / "rules.md").is_file()
    if memory:
        prompt += " Read rules.md before proposing any edits, paging through it if necessary."
    limit = int(os.environ.get("IMPROVER_TIMEOUT_SECS", 1800))
    cmd = ["timeout", "--signal=TERM", "--kill-after=15s", f"{limit}s", str(launcher), str(folder.resolve()),
           "--mode", "json", "--no-session", "--no-extensions", "--no-mcp", "--no-skills",
           "--no-prompt-templates", "--no-context-files", "--no-approve", "--tools", "read",
           "--provider", os.environ["RPOD_PI_PROVIDER"], "--model", MODEL, "--", prompt]
    done = subprocess.run(cmd, env=dict(os.environ, RPOD_PI_READONLY="1", RPOD_PI_MODEL=MODEL),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    log = folder.parent / f"{folder.name}.out.txt"
    log.write_text(done.stdout + "\n--- stderr\n" + done.stderr, encoding="utf-8")
    result = read_pi_result(io.StringIO(done.stdout), done.returncode, MODEL)
    if result["is_error"]:
        raise RuntimeError(f"{result['error']}; see {log}")
    if memory and not {"rules.md", "/workspace/rules.md"}.intersection(result["read_paths"]):
        raise RuntimeError(f"Pi did not successfully read rules.md; see {log}")
    edits = _json_list(result["result"])
    if not isinstance(edits, list) or len(edits) > k or any(not isinstance(edit, dict) for edit in edits):
        raise ValueError(f"Pi must return a JSON array of at most {k} edit objects; see {log}")
    (folder / "candidates.json").write_text(json.dumps(edits, indent=2) + "\n", encoding="utf-8")
    return edits


def run(folder, k):
    """Call the improver; return its list of edits. Its output is saved beside the folder."""
    prompt = FRAME.format(k=k)
    template = os.environ.get("IMPROVER_CMD")
    if os.environ.get("IMPROVER_BACKEND") == "pi":
        if template:
            raise ValueError("IMPROVER_CMD and the Pi backend cannot both be selected")
        return _pi(folder, k)
    out = folder / "candidates.json"
    waiter = Q.Waiter(folder.parent / f"{folder.name}.quota-wait.json", MODEL)
    while True:
        if template:
            done = _custom(folder, prompt, template)
        elif MODEL.startswith("gpt-"):
            done = _codex(folder, prompt)
        else:
            done = _claude(folder, prompt)
        output = done.stdout + "\n--- stderr\n" + done.stderr
        log = folder.parent / f"{folder.name}.out.txt"
        log.write_text(output, encoding="utf-8")
        message = None
        if Q.enabled() and not template:
            if MODEL.startswith("gpt-"):
                message = Q.codex_quota(done.stdout)
                # _codex currently uses plain text, not --json. A nonzero exit
                # with valid candidates can also be a timeout after success;
                # preserve that existing behavior instead of retrying it.
                if not message and done.returncode != 0 and not out.exists():
                    message = Q.codex_text_quota(done.stdout, done.stderr)
            else:
                message = getattr(done, "quota_message", None)
        if not message:
            break
        # Preserve evidence and reject any partially written quota-attempt candidates.
        stamp = time.time_ns()
        log.with_name(f"{folder.name}.quota-{stamp}.out.txt").write_text(output, encoding="utf-8")
        if out.exists():
            out.rename(folder.parent / f"{folder.name}.quota-{stamp}.candidates.json")
        waiter.wait(Q.QuotaExceeded([message]))
    if not out.exists():
        raise RuntimeError(f"the improver wrote no candidates.json (exit {done.returncode}); see {folder.name}.out.txt")
    edits = json.loads(out.read_text(encoding="utf-8-sig"))
    if not isinstance(edits, list):
        raise ValueError("candidates.json is not a list")
    return edits[:k]
