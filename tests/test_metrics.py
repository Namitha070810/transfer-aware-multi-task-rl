import json

import numpy as np
import pandas as pd

from src.analysis.metrics import aggregate, bootstrap_ci, iqm, run_metrics

TASKS = ["a", "b"]


def make_log():
    steps = [0, 100, 200, 300, 400]
    sa, sb = [0.0, 0.4, 0.8, 1.0, 1.0], [0.0, 0.0, 0.2, 0.6, 0.4]
    return pd.DataFrame({
        "step": steps, "wall_s": [0, 60, 120, 180, 240], "sched_s": [0, 1, 1, 1, 1], "sps": [0, 50, 50, 50, 50],
        "success_a": sa, "success_b": sb, "return_a": [-50, -30, -10, -5, -5], "return_b": [-50, -50, -40, -20, -30],
        "steps_on_task": [json.dumps([0, 0])] * 4 + [json.dumps([300, 100])]})


def test_run_metrics_known_values():
    m = run_metrics(make_log(), TASKS)
    assert np.isclose(m["final_success_a"], np.mean([0.8, 1.0, 1.0]))
    assert np.isclose(m["final_success_b"], np.mean([0.2, 0.6, 0.4]))
    assert np.isclose(m["final_success"], (m["final_success_a"] + m["final_success_b"]) / 2)
    assert np.isclose(m["worst_task_final_success"], m["final_success_b"])
    assert m["steps_to_50pct"] == 200 and m["steps_to_80pct"] == 300
    assert np.isclose(m["forgetting"], np.mean([0.0, 0.6 - 0.4]))      # a: 1-1, b: 0.6-0.4
    assert np.isclose(m["wall_min"], 4.0) and np.isclose(m["sched_overhead_pct"], 100 * 4 / 240)
    assert np.isclose(m["step_share_a"], 0.75)
    assert np.isclose(m["final_return_a"], np.mean([-10, -5, -5]))


def test_auc_matches_trapezoid():
    m = run_metrics(make_log(), TASKS)
    mean_s = (np.array([0.0, 0.4, 0.8, 1.0, 1.0]) + np.array([0.0, 0.0, 0.2, 0.6, 0.4])) / 2
    assert np.isclose(m["auc_success"], np.trapezoid(mean_s, [0, 100, 200, 300, 400]) / 400)


def test_threshold_not_reached_is_nan():
    df = make_log()
    df["success_a"] = 0.1
    df["success_b"] = 0.1
    assert np.isnan(run_metrics(df, TASKS)["steps_to_50pct"])


def test_iqm_and_bootstrap():
    assert np.isclose(iqm([0, 1, 2, 3, 100, -100, 4, 5]), np.mean([1, 2, 3, 4]))
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0])
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci(np.arange(20.0))
    assert lo < 9.5 < hi


def test_aggregate_table():
    runs = [{"final_success": v, "steps_to_50pct": s} for v, s in [(0.6, 100), (0.8, np.nan), (1.0, 300)]]
    t = aggregate(runs, ["final_success", "steps_to_50pct"]).set_index("metric")
    assert np.isclose(t.loc["final_success", "mean"], 0.8) and t.loc["steps_to_50pct", "n"] == 2
