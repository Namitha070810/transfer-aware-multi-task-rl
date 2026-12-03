"""Command-line scripts, run in a temporary working directory with synthetic inputs."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTHONPATH": ROOT, "PYTHONWARNINGS": "ignore", "MPLBACKEND": "Agg"}


def run(script, *args, cwd):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], cwd=cwd, env=ENV,
                          capture_output=True, text=True)


def synthetic_runs(path, metrics):
    rng = np.random.default_rng(0)
    rows = []
    for sched, mu in [("a", 0.3), ("b", 0.6), ("c", 0.6)]:
        for seed in range(5):
            rows.append({"experiment": "x", "scheduler": sched, "seed": seed,
                         **{m: mu + rng.normal(0, 0.02) for m in metrics}})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_final_stats_pairwise_tests(tmp_path):
    (tmp_path / "reports").mkdir()
    metrics = ["final_success", "auc_success", "final_return", "forgetting", "steps_to_50pct",
               "worst_task_final_success"]
    synthetic_runs(tmp_path / "reports" / "x_runs.csv", metrics)
    r = run("final_stats.py", "--experiment", "x", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(tmp_path / "reports" / "x_pairwise_tests.csv")
    assert len(t) == 3 * len(metrics)                                  # 3 scheduler pairs
    ab = t[(t.metric == "final_success") & (t.A == "a") & (t.B == "b")].iloc[0]
    assert ab.diff_A_minus_B < -0.2 and ab.welch_p < 0.001 and ab.ci_hi < 0
    bc = t[(t.metric == "final_success") & (t.A == "b") & (t.B == "c")].iloc[0]
    assert bc.welch_p > 0.05 and bc.ci_lo < 0 < bc.ci_hi


def test_report_metrics_collects_runs(tmp_path):
    for sched in ("a", "b"):
        for seed in range(3):
            d = tmp_path / "results" / "runs" / "x" / f"{sched}_s{seed}"
            d.mkdir(parents=True)
            row = {"experiment": "x", "scheduler": sched, "seed": seed, "final_success": 0.5 + 0.1 * seed,
                   "worst_task_final_success": 0.1, "final_return": -5.0, "auc_success": 0.4,
                   "steps_to_50pct": 1000.0, "steps_to_80pct": np.nan, "forgetting": 0.0, "wall_min": 1.0,
                   "sched_overhead_pct": 0.0}
            pd.DataFrame([row]).to_csv(d / "metrics.csv", index=False)
    r = run("report_metrics.py", "--experiment", "x", "--out", "reports", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    runs = pd.read_csv(tmp_path / "reports" / "x_runs.csv")
    summ = pd.read_csv(tmp_path / "reports" / "x_summary.csv")
    assert len(runs) == 6
    fs = summ[(summ.scheduler == "a") & (summ.metric == "final_success")].iloc[0]
    assert fs["mean"] == 0.6 and fs["n"] == 3
    assert (tmp_path / "reports" / "x_headline.csv").exists()


def test_report_metrics_fails_cleanly_without_runs(tmp_path):
    r = run("report_metrics.py", "--experiment", "none", cwd=tmp_path)
    assert r.returncode != 0 and "no finished runs" in (r.stderr + r.stdout)


def test_make_figures_cheap_modules(tmp_path):
    r = run("make_figures.py", "m0", "m1", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    for f in ("m0_simulator_speed.png", "m1_observation_padding.png"):
        assert (tmp_path / "reports" / "figures" / f).stat().st_size > 5_000


def test_reproduce_refuses_without_saved_runs(tmp_path):
    r = run("reproduce.py", cwd=tmp_path)
    assert r.returncode == 2 and "results/runs not found" in r.stdout
