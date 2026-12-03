"""Run-completion markers and checkpoint pruning (disk is tight: ~28 GB free)."""
import glob
import json
import os


def is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "done.json"))


def mark_done(run_dir: str, info: dict | None = None) -> None:
    with open(os.path.join(run_dir, "done.json"), "w") as f:
        json.dump(info or {}, f)


def prune_checkpoints(run_dir: str, pattern: str = "*.pt", keep: int = 0) -> list[str]:
    """Delete all but the `keep` most recently modified checkpoints; returns removed paths."""
    files = sorted(glob.glob(os.path.join(run_dir, pattern)), key=os.path.getmtime, reverse=True)
    removed = files[keep:]
    for f in removed:
        os.remove(f)
    return removed
