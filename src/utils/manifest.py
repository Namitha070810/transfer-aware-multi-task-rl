"""Run manifest: what code, libraries and config produced a result."""
import datetime
import importlib.metadata as md
import json
import platform
import subprocess
import sys

PACKAGES = ["torch", "gymnasium", "gymnasium-robotics", "mujoco", "metaworld", "numpy", "pandas", "hydra-core"]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def build_manifest(config: dict) -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {"created": datetime.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD") or None, "git_dirty": bool(_git("status", "--porcelain")),
            "python": sys.version.split()[0], "machine": platform.machine(), "packages": versions,
            "argv": sys.argv, "config": config}


def write_manifest(path: str, config: dict) -> dict:
    m = build_manifest(config)
    with open(path, "w") as f:
        json.dump(m, f, indent=2, default=str)
    return m
