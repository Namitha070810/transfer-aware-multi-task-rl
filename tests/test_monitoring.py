import numpy as np

from src.monitoring.monitor import TaskMonitor, learning_progress


def test_learning_progress_recovers_known_slopes():
    h = np.stack([np.arange(6) * 0.05, np.full(6, 0.4), 1 - np.arange(6) * 0.1], axis=1)
    lp = learning_progress(h, window=5)
    assert np.allclose(lp, [0.05, 0.0, -0.1])


def test_learning_progress_needs_three_points():
    assert np.all(learning_progress(np.array([[0.1], [0.5]]), 5) == 0)


def test_window_uses_only_recent_rows():
    h = np.concatenate([np.zeros(10), np.arange(5) * 0.1])[:, None]
    assert np.isclose(learning_progress(h, 5)[0], 0.1)


def test_snapshot_signals():
    m = TaskMonitor(["a", "b"], window=5, prior={"a": 0.0, "b": 1.0}, prior_weight=0.5)
    for s in ([0.0, 0.0], [0.2, 0.0], [0.4, 0.0], [0.6, 0.0]):
        m.record(np.array(s), np.zeros(2), chosen=0, steps=100)
    s = m.snapshot()
    assert np.isclose(s["lp"][0], 0.2) and s["lp"][1] == 0
    assert np.isclose(s["lp_norm"][0], 1.0) and s["lp_norm"][1] == 0
    assert np.allclose(s["success_ema"], [0.5, 0.0])
    assert np.allclose(s["difficulty"], [0.5 * 0 + 0.5 * 0.5, 0.5 * 1 + 0.5 * 1.0])
    assert np.allclose(s["need"], [0.5, 1.0])
    assert s["chunk"] == 4 and s["visits"][0] == 4 and s["steps_on_task"][0] == 400


def test_empty_monitor_snapshot_is_safe():
    s = TaskMonitor(["a", "b"]).snapshot()
    assert s["chunk"] == 0 and np.all(s["lp"] == 0) and s["T"].shape == (2, 2)
