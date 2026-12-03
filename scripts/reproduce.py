"""Rebuild every report from the saved run logs and check it against the committed numbers.

PYTHONPATH=. python scripts/reproduce.py            # regenerate reports + figures, then verify
PYTHONPATH=. python scripts/reproduce.py --no-figures
PYTHONPATH=. python scripts/reproduce.py --skip-check

What it does (no training; needs results/runs/*, results/transfer*, results/calibration from a previous run):
 1. re-derives each run's metrics from its log.csv and checks them against the stored metrics.csv
 2. report_metrics for every experiment, final_stats, ablation_report, calibration table, figures
 3. compares every regenerated reports/*.csv with the copy that was there before (numeric tolerance 1e-9)
Exit code 0 only if everything matches.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from src.analysis.metrics import run_metrics

EXPERIMENTS = ["pilot", "replay_mixed", "replay_weighted", "final_b4", "ablation_b4"]
TASKS = {"pilot": ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"],
         "replay_mixed": ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"],
         "replay_weighted": ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"],
         "final_b4": ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"],
         "ablation_b4": ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"]}


def sh(*cmd: str) -> None:
    env = {**os.environ, "PYTHONPATH": ".", "PYTHONWARNINGS": "ignore"}
    r = subprocess.run([sys.executable, *cmd], env=env, capture_output=True, text=True)
    status = "ok " if r.returncode == 0 else "FAIL"
    print(f"  [{status}] {' '.join(cmd)}")
    if r.returncode:
        print(r.stdout[-800:], r.stderr[-800:])
        raise SystemExit(r.returncode)


def check_run_metrics() -> list[str]:
    """Recompute metrics from log.csv for every finished run and compare with metrics.csv."""
    problems, n = [], 0
    for exp in EXPERIMENTS:
        for f in sorted(glob.glob(f"results/runs/{exp}/*/metrics.csv")):
            log = f.replace("metrics.csv", "log.csv")
            stored = pd.read_csv(f).iloc[0]
            fresh = run_metrics(pd.read_csv(log), TASKS[exp])
            n += 1
            for k, v in fresh.items():
                s = stored.get(k)
                if s is None or not (np.isclose(float(s), v, rtol=1e-9, atol=1e-9) or (np.isnan(v) and np.isnan(float(s)))):
                    problems.append(f"{f}: {k} stored={s} recomputed={v}")
    print(f"  recomputed metrics for {n} runs; {len(problems)} mismatches")
    return problems


def compare_reports(before: str) -> list[str]:
    problems = []
    for old in sorted(glob.glob(f"{before}/*.csv")):
        name = os.path.basename(old)
        new = f"reports/{name}"
        if not os.path.exists(new):
            problems.append(f"{name}: missing after reproduction")
            continue
        a, b = pd.read_csv(old), pd.read_csv(new)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            problems.append(f"{name}: shape/columns differ {a.shape} vs {b.shape}")
            continue
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                if not np.allclose(a[c], b[c], rtol=1e-9, atol=1e-9, equal_nan=True):
                    problems.append(f"{name}: column {c} differs")
            elif not a[c].astype(str).equals(b[c].astype(str)):
                problems.append(f"{name}: column {c} differs")
    return problems


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--skip-check", action="store_true")
    a = p.parse_args()
    if not os.path.isdir("results/runs"):
        print("results/runs not found: this script rebuilds reports from saved runs; re-run the experiments first")
        return 2
    backup = tempfile.mkdtemp(prefix="reports_before_")
    for f in glob.glob("reports/*.csv"):
        shutil.copy(f, backup)
    problems = []
    print("1. metrics from logs vs stored metrics.csv")
    problems += check_run_metrics()
    print("2. regenerate reports")
    for exp in EXPERIMENTS:
        if glob.glob(f"results/runs/{exp}/*/metrics.csv"):
            sh("scripts/report_metrics.py", "--experiment", exp)
    sh("scripts/final_stats.py", "--experiment", "final_b4")
    if os.path.exists("results/transfer_b4/matrix.npy"):
        sh("scripts/ablation_report.py")
    sh("scripts/make_calibration_table.py")
    shutil.copy("results/calibration/summary.csv", "reports/calibration_summary.csv")
    if not a.no_figures:
        sh("scripts/make_figures.py")
    if not a.skip_check:
        print("3. regenerated CSVs vs committed copies")
        problems += compare_reports(backup)
    shutil.rmtree(backup, ignore_errors=True)
    if problems:
        print(f"\nREPRODUCTION MISMATCH ({len(problems)}):")
        print("\n".join(problems[:30]))
        return 1
    print("\nREPRODUCTION OK: every regenerated number matches the committed reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
