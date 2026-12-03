"""Regression tests: the committed reports must still say what docs/RESULTS.md says, and metrics must be
re-derivable from the saved logs."""
import glob
import os

import numpy as np
import pandas as pd
import pytest

from src.analysis.metrics import run_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B4 = ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"]
A4 = ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"]


def rep(name):
    return pd.read_csv(os.path.join(ROOT, "reports", name))


def test_final_comparison_headline_numbers():
    r = rep("final_b4_runs.csv")
    m = r.groupby("scheduler").final_success.mean()
    expected = {"transfer_aware": 0.542, "learning_progress": 0.533, "random": 0.515, "uniform": 0.468,
                "difficulty": 0.443}
    for k, v in expected.items():
        assert round(m[k], 3) == pytest.approx(v, abs=1e-3), k
    assert len(r) == 25 and r.groupby("scheduler").size().eq(5).all()


def test_ablation_headline_numbers():
    t = rep("ablation_b4_comparison.csv").set_index("variant")
    assert t.loc["ta_no_lp", "final_success_mean"] == pytest.approx(0.386, abs=1e-3)
    assert t.loc["ta_no_transfer", "final_success_mean"] == pytest.approx(0.567, abs=1e-3)
    assert t.loc["transfer_aware (full, same seeds)", "final_success_mean"] == pytest.approx(0.567, abs=1e-3)
    assert (rep("ablation_b4_runs.csv").groupby("scheduler").size() == 3).all()


def test_replay_mode_numbers():
    t = rep("replay_mode_comparison.csv")
    means = t.groupby("replay").final_success.mean()
    assert means["current"] == pytest.approx(0.345, abs=2e-3)
    assert means["mixed"] == pytest.approx(0.518, abs=2e-3)
    assert means["weighted"] == pytest.approx(0.517, abs=2e-3)


def test_transfer_matrix_numbers():
    s = rep("transfer_matrix_summary.csv")
    assert len(s) == 12 and int(s.significant.sum()) == 6
    row = s[(s.source == "fetch_push") & (s.target == "fetch_reach_tight")].iloc[0]
    assert row.T_mean == pytest.approx(-0.690, abs=1e-3) and bool(row.significant)
    b = rep("transfer_b4_matrix_summary.csv")
    assert len(b) == 12 and int(b.significant.sum()) == 1 and (b.T_mean < 0).sum() == 9


def test_calibration_numbers():
    s = rep("calibration_summary.csv")
    c = s[s.impl == "custom"].set_index("task")
    assert c.loc["fetch_reach", "final_success"].startswith("1.00")
    assert c.loc["mw_drawer-close", "final_success"].startswith("1.00")
    assert c.loc["mw_pick-place", "final_success"].startswith("0.00")


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "results/runs/final_b4/*/metrics.csv")),
                    reason="raw run logs (results/) not present")
def test_metrics_rederive_from_logs_for_all_final_runs():
    files = sorted(glob.glob(os.path.join(ROOT, "results/runs/final_b4/*/metrics.csv")))
    assert len(files) == 25
    for f in files:
        stored = pd.read_csv(f).iloc[0]
        fresh = run_metrics(pd.read_csv(f.replace("metrics.csv", "log.csv")), B4)
        for k, v in fresh.items():
            s = float(stored[k])
            assert (np.isnan(v) and np.isnan(s)) or np.isclose(s, v, rtol=1e-9, atol=1e-9), (f, k)


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "results/runs/pilot/*/metrics.csv")),
                    reason="raw run logs (results/) not present")
def test_metrics_rederive_from_logs_for_pilot_runs():
    for f in sorted(glob.glob(os.path.join(ROOT, "results/runs/pilot/*/metrics.csv"))):
        stored = pd.read_csv(f).iloc[0]
        fresh = run_metrics(pd.read_csv(f.replace("metrics.csv", "log.csv")), A4)
        assert stored["final_success"] == pytest.approx(fresh["final_success"], abs=1e-9)
