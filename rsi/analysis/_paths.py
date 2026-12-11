"""Shared locations for the analysis scripts (all relative to the repository, so the repo can live anywhere)."""
import os, pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
SKILL_CODE = REPO / ".claude" / "skills" / "rpod-constraint-integration" / "code"
FEAS = REPO / "rsi" / "feasibility"
RESULTS = REPO / "rsi" / "results"
HISTORICAL = RESULTS / "historical"
C50 = HISTORICAL / "campaign50"
C30 = HISTORICAL / "campaign30"
PAPER = REPO / "rsi" / "paper"
RAW = REPO / "test-results" / "rpod-batch"  # raw batch logs + harvested agent outputs (not in git)
WORKTREES = pathlib.Path(os.environ.get("WORKTREE_BASE", pathlib.Path.home() / "rpod-wt"))


def run_tree(batch, run):
    """Folder holding a run's agent outputs: the harvested copy if there is one, else the live batch worktree."""
    harvested = RAW / batch / run / "agent_outputs"
    tree = harvested if (harvested / "MANIFEST.json").exists() else WORKTREES / f"{batch}-{run}"
    # agent output paths are deep; the \\?\ form lifts Windows' 260-character path limit
    return pathlib.Path("\\\\?\\" + str(tree.resolve())) if os.name == "nt" else tree


def fig_path(figs_dir):
    """A facts file's figs_dir (repo-relative, or absolute in older facts) as a readable path."""
    p = pathlib.Path(figs_dir)
    p = p if p.is_absolute() or str(p).startswith("\\\\?\\") else REPO / p
    return pathlib.Path("\\\\?\\" + str(p.resolve())) if os.name == "nt" and not str(p).startswith("\\\\?\\") else p
