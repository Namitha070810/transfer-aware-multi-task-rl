import numpy as np
import pandas as pd

from src.transfer import offline_matrix as om


def test_pipeline_end_to_end_on_tiny_budget(tmp_path, monkeypatch):
    tasks = ["fetch_reach", "fetch_reach_tight"]
    monkeypatch.setattr(om, "TASKS", tasks)
    monkeypatch.setattr(om, "ROOT", str(tmp_path))
    monkeypatch.setattr(om, "K_SRC", dict.fromkeys(tasks, 1000))
    monkeypatch.setattr(om, "B_TGT", dict.fromkeys(tasks, 1000))
    monkeypatch.setattr(om, "EVAL_EVERY", dict.fromkeys(tasks, 500))
    p1, p2 = om.jobs([0, 1])
    assert len(p1) == 2 * 2 * 2 and len(p2) == 2 * 2           # seeds x (2 pretrain + 2 scratch); seeds x 2 ordered pairs
    for j in p1 + p2:
        om.run_job(j)
    assert om.run_job(p1[0]).endswith("s0")                     # finished jobs are skipped
    cells, summary = om.summarize([0, 1])
    assert len(cells) == 4 and len(summary) == 2
    assert {"T_mean", "ci_lo", "ci_hi", "significant", "direction", "jumpstart_mean"} <= set(summary.columns)
    assert np.allclose(cells["T"], cells["auc_transfer"] - cells["auc_scratch"])
    M = om.to_matrix(summary, tasks)
    assert M.shape == (2, 2) and M[0, 0] == 0 and M[1, 1] == 0


def test_summarize_flags_significance(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "TASKS", ["a", "b"])
    rows = lambda vals: pd.DataFrame({"source": "a", "target": "b", "seed": range(len(vals)), "T": vals,
                                      "jumpstart": 0.0, "final_gain": 0.0, "auc_transfer": 0.0, "auc_scratch": 0.0})
    monkeypatch.setattr(om, "cell_metrics", lambda i, j, s: {**rows([0.3, 0.32, 0.28]).iloc[s].to_dict(), "source": i, "target": j}
                        if i == "a" else {**rows([-0.1, 0.3, 0.0]).iloc[s].to_dict(), "source": i, "target": j})
    _, summ = om.summarize([0, 1, 2])
    ab = summ[summ.source == "a"].iloc[0]
    ba = summ[summ.source == "b"].iloc[0]
    assert ab.significant and ab.direction == "positive"
    assert not ba.significant and ba.direction == "none"


def test_compare_matrices_perfect_and_reversed():
    A = np.array([[0, 1, 2], [3, 0, 4], [5, 6, 0]], float)
    assert np.isclose(om.compare_matrices(A, A)["spearman_rho"], 1.0)
    off = A.copy(); off[~np.eye(3, dtype=bool)] *= -1
    assert np.isclose(om.compare_matrices(off, A)["spearman_rho"], -1.0)
