"""Print the --settings JSON that fences one batch run into its own worktree.

Usage: python isolation_settings.py <own_worktree> <worktree_base> [extra_blocked_dir ...]

Blocks file tools (and the simple shell reads Claude Code maps onto them) from:
  - every other worktree under <worktree_base> (other runs, earlier batches)
  - ~/.claude (memory folders, session transcripts, user settings of every project)
  - ~/OneDrive (the source repo, other projects, pre-move batch worktrees)
  - any extra directories given (e.g. the repo the batch is launched from)
Deny rules hold even under --dangerously-skip-permissions.
"""
import json
import os
import pathlib
import sys
from contextlib import contextmanager

# Read rules cover every file-reading tool (Glob, Grep) and Edit rules every file-editing tool
# (Write); the CLI warns that separate Write/Glob/Grep path rules are never matched.
TOOLS = ("Read", "Edit")


@contextmanager
def worktree_guard(base, *, exclusive=False):
    """On Linux, keep cleanup from removing paths used by active sandboxes.

    The batch shell holds the matching shared flock for its whole lifetime.
    Cleanup takes an exclusive lock, shared by all clones using this base.
    Keep the lock outside the base so cleanup and directory enumeration leave it alone.
    Windows retains its existing behavior.
    """
    if not sys.platform.startswith("linux"):
        yield
        return
    import fcntl
    base = pathlib.Path(base).resolve()
    lock = base.with_name(base.name + ".lifecycle.lock")
    with lock.open("a") as handle:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Waiting for active batches before worktree cleanup: {lock}", flush=True)
            fcntl.flock(handle, mode)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def codex_profile(own, base, extra):
    """Equivalent path exclusions for Codex; MXC keeps concurrent runs independent."""
    own = own.resolve()
    dirs = blocked_dirs(own, base, extra)
    # Every Codex home (logins of all accounts), not only the one in use.
    dirs += [p for p in pathlib.Path.home().glob(".codex*") if p.is_dir()]
    dirs += [pathlib.Path.home() / ".codex"]
    # The run's .git is fenced off only on Windows. On Linux the sandbox makes `rg` print ".git: Permission denied",
    # and agents then believed the whole skill was blocked (11 of 80 runs gave up). Git is off anyway (GIT_DIR points
    # to a missing folder), and the repository's real .git lies in the fenced-off repo.
    if os.name == "nt":
        dirs.append(own / ".git")
    codex_home = __import__("os").environ.get("CODEX_HOME")
    if codex_home:
        dirs.append(pathlib.Path(codex_home).resolve())
    lines = ['default_permissions = "rpod"', 'approval_policy = "never"',
             'windows.sandbox = "mxc"', 'features.prefer_mxc = false',
             'memories.use_memories = false', 'memories.generate_memories = false',
             'features.memories = false', 'features.remote_plugin = false',
             'plugins._default.enabled = false', 'features.apps = false',
             'features.hooks = false', 'web_search = "disabled"', 'agents.enabled = false',
             '[permissions.rpod.network]', 'enabled = false',
             '[permissions.rpod.filesystem]', '":root" = "read"',
             f'{json.dumps(own.as_posix())} = "write"']
    for path in dict.fromkeys(p.resolve() for p in dirs):
        if path == own or path in own.parents:
            raise ValueError(f"Run folder must be outside excluded path: {path}")
        # The Linux sandbox (bubblewrap) fails on a path that does not exist, such as .git in the improver's folder.
        if path.exists():
            lines.append(f'{json.dumps(path.as_posix())} = "deny"')
    return "\n".join(lines)


def codex_overrides(own, base, extra):
    text = codex_profile(own, base, extra)
    top, filesystem = text.split('[permissions.rpod.filesystem]\n')
    top = top.split('[permissions.rpod.network]')[0]
    return top.splitlines() + ['permissions.rpod.network.enabled=false',
                              'permissions.rpod.filesystem={' + ','.join(filesystem.splitlines()) + '}']


def rule_root(path: pathlib.Path) -> str:
    # Claude Code permission paths: //c/Users/... is an absolute Windows path.
    p = path.resolve().as_posix()
    if len(p) > 1 and p[1] == ":":
        p = "/" + p[0].lower() + p[2:]
    return "/" + p if not p.startswith("//") else p


def around(d: pathlib.Path, own: pathlib.Path):
    """d itself, or, if d holds own, every folder in it except the way down to own."""
    if d != own and d not in own.parents:
        return [d]
    if d == own or not d.is_dir():
        return []
    return [x for c in d.iterdir() if c.is_dir() for x in around(c.resolve(), own)]


def blocked_dirs(own: pathlib.Path, base: pathlib.Path, extra):
    own = own.resolve()
    dirs = []
    if base.exists():
        dirs += [d for d in base.iterdir() if d.is_dir() and d.resolve() != own]
    home = pathlib.Path.home()
    dirs += [home / ".claude", home / "OneDrive"]
    dirs += [pathlib.Path(x) for x in extra]
    # RPOD_EXTRA_DENY: more folders to fence off, separated by os.pathsep (on the cluster: other experiments' clones,
    # the shared results, the git store). One that holds the run's own folder is fenced off except for that folder.
    for x in filter(None, os.environ.get("RPOD_EXTRA_DENY", "").split(os.pathsep)):
        dirs += around(pathlib.Path(x).resolve(), own)
    out, seen = [], set()
    for d in dirs:
        r = d.resolve()
        # Never fence off the run's own worktree (or a folder that contains it).
        if r == own or r in own.parents or str(r).lower() in seen or not r.exists():
            continue
        seen.add(str(r).lower())
        out.append(r)
    # Drop directories already covered by a blocked parent.
    return [d for d in out if not any(o != d and o in d.parents for o in out)]


def main():
    args = sys.argv[1:]
    codex = args[:1] in (["--codex"], ["--codex-args"])
    overrides = args[:1] == ["--codex-args"]
    if codex:
        args = args[1:]
    own, base = map(pathlib.Path, args[:2])
    if codex:
        print("\n".join(codex_overrides(own, base, args[2:])) if overrides else codex_profile(own, base, args[2:]))
        return
    dirs = blocked_dirs(own, base, args[2:])
    deny = [f"{tool}({rule_root(d)}/**)" for d in dirs for tool in TOOLS]
    print(json.dumps({"autoMemoryEnabled": False, "permissions": {"deny": deny}}))


if __name__ == "__main__":
    main()
