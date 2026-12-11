"""Copy what each batch agent produced out of its worktree into the batch results, so the worktrees can be deleted.

For every run in test-results/rpod-batch/<batch>/<run>, finds its worktree (WORKTREE_BASE/<batch>-<run>, or the older
<repo>.worktrees/rpod-batch-<batch>-<run>) and copies every untracked or modified file (git status, caches skipped)
to <run>/agent_outputs/, keeping relative paths. Tracked-file edits also go to <run>/tracked_changes.patch.
Writes <run>/agent_outputs/MANIFEST.json. Re-running skips runs that already have a manifest unless --force.
Usage: harvest_agent_outputs.py [--force] [batch ...]   |   harvest_agent_outputs.py --run <batch> <run>"""
import hashlib, json, os, pathlib, shutil, subprocess, sys

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "test-results" / "rpod-batch"
HOMES = [pathlib.Path(os.environ.get("WORKTREE_BASE", pathlib.Path.home() / "rpod-wt")), REPO.parent / f"{REPO.name}.worktrees"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def lp(p):
    """Windows long-path form (agent output paths can pass 260 characters)."""
    p = os.path.abspath(p)
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p


def worktree(batch, run):
    for h in HOMES:
        for name in (f"{batch}-{run}", f"rpod-batch-{batch}-{run}"):
            if (h / name).is_dir():
                return h / name
    return None


def git(wt, *args):
    return subprocess.run(["git", "-C", str(wt), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def harvest(batch, run, force=False):
    out = RESULTS / batch / run / "agent_outputs"
    if (out / "MANIFEST.json").exists() and not force:
        return "skip"
    wt = worktree(batch, run)
    if wt is None:
        return "no worktree"
    st = git(wt, "status", "--porcelain=v1", "-uall", "-z")
    if st.returncode:
        return "git status failed: " + st.stderr.strip()[:120]
    files, entries = [], [e for e in st.stdout.split("\0") if e]
    for e in entries:
        code, path = e[:2], e[3:]
        if code.startswith("R"):  # rename: the next entry is the old path
            continue
        if SKIP_PARTS & set(pathlib.PurePosixPath(path).parts) or path.endswith(".pyc"):
            continue
        files.append((code.strip() or "?", path))
    if out.exists():
        shutil.rmtree(lp(out))
    manifest = {"batch": batch, "run": run, "worktree": str(wt), "head": git(wt, "rev-parse", "HEAD").stdout.strip(), "files": []}
    for code, path in files:
        src = wt / path
        if not os.path.isfile(lp(src)):
            manifest["files"].append({"path": path, "status": code, "copied": False}); continue
        dst = out / path
        os.makedirs(lp(dst.parent), exist_ok=True)
        shutil.copy2(lp(src), lp(dst))
        with open(lp(dst), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:16]
        manifest["files"].append({"path": path, "status": code, "bytes": os.path.getsize(lp(dst)), "sha256_16": digest})
    patch = git(wt, "diff", "HEAD").stdout
    if patch.strip():
        (RESULTS / batch / run / "tracked_changes.patch").write_text(patch, encoding="utf-8")
    manifest["tracked_changes"] = bool(patch.strip())
    os.makedirs(lp(out), exist_ok=True)
    with open(lp(out / "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return f"{len(manifest['files'])} files"


def main():
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv[1:]
    if args[:1] == ["--run"]:  # one run, called by run-rpod-batch.sh when the agent finishes
        msg = harvest(args[1], args[2], force=True)
        print(f"{args[1]}/{args[2]}: {msg}")
        sys.exit(0 if msg.endswith("files") else 1)
    batches = args or sorted(p.name for p in RESULTS.iterdir() if p.is_dir() and any(q.is_dir() for q in p.iterdir()))
    bad = 0
    for b in batches:
        for r in sorted(p.name for p in (RESULTS / b).iterdir() if p.is_dir()):
            msg = harvest(b, r, force)
            bad += not (msg == "skip" or msg.endswith("files"))
            print(f"{b}/{r}: {msg}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
