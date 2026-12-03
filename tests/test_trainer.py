import csv
import json

import numpy as np

from src.schedulers import build_scheduler
from src.training.multitask_trainer import MultiTaskTrainer, TrainerConfig
from src.transfer.online_estimator import OnlineTransfer

TASKS = ["fetch_reach", "fetch_reach_tight"]
CFG = TrainerConfig(total_steps=1500, chunk_steps=500, eval_episodes=2, start_steps=300, utd=0.2,
                    batch_size=32)


def read(path):
    return list(csv.DictReader(open(path)))


def test_uniform_run_logs_and_alternates(tmp_path):
    tr = MultiTaskTrainer(TASKS, build_scheduler("uniform", 2), CFG, seed=0, out_dir=str(tmp_path),
                          estimator=OnlineTransfer(2))
    rows = read(tr.run())
    assert len(rows) == 1 + 3                                   # step-0 eval + three chunks
    assert [r["chosen"] for r in rows] == ["-1", "0", "1", "0"]
    assert rows[0]["chosen_task"] == "init" and rows[1]["chosen_task"] == "fetch_reach"
    assert int(rows[-1]["step"]) == 1500
    assert sum(json.loads(rows[-1]["steps_on_task"])) == 1500
    assert np.array(json.loads(rows[-1]["T_hat"])).shape == (2, 2)
    assert 0.0 <= float(rows[-1]["mean_success"]) <= 1.0


def test_fixed_scheduler_trains_one_task_only(tmp_path):
    tr = MultiTaskTrainer(TASKS, build_scheduler("fixed", 2, task=1), CFG, seed=0, out_dir=str(tmp_path))
    rows = read(tr.run())
    assert {r["chosen"] for r in rows[1:]} == {"1"}
    assert tr.bufs[0].size == 0 and tr.bufs[1].size > 0


def test_same_seed_is_reproducible(tmp_path):
    def go(sub):
        tr = MultiTaskTrainer(TASKS, build_scheduler("random", 2), CFG, seed=3, out_dir=str(tmp_path / sub))
        return [(r["chosen"], r["success_fetch_reach"]) for r in read(tr.run())]
    assert go("a") == go("b")


def test_mixed_replay_samples_from_all_visited_tasks(tmp_path):
    cfg = TrainerConfig(**{**CFG.__dict__, "replay_mode": "mixed"})
    tr = MultiTaskTrainer(TASKS, build_scheduler("uniform", 2), cfg, seed=0, out_dir=str(tmp_path))
    tr.run()
    assert tr.agent.updates > 0 and all(b.size > 0 for b in tr.bufs.values())


def test_pretrained_agent_is_used_and_final_checkpoint_saved(tmp_path):
    a = MultiTaskTrainer(TASKS, build_scheduler("fixed", 2, task=0), CFG, seed=0, out_dir=str(tmp_path / "a"))
    a.run(save_final=True)
    assert (tmp_path / "a" / "final.pt").exists()
    b = MultiTaskTrainer(TASKS, build_scheduler("fixed", 2, task=1), CFG, seed=0, out_dir=str(tmp_path / "b"),
                         agent=a.agent)
    assert b.agent is a.agent and b.agent.updates == a.agent.updates


def test_weighted_replay_mode_trains_and_bad_mode_rejected(tmp_path):
    cfg = TrainerConfig(**{**CFG.__dict__, "replay_mode": "weighted", "focus_share": 0.5})
    tr = MultiTaskTrainer(TASKS, build_scheduler("uniform", 2), cfg, seed=0, out_dir=str(tmp_path / "w"))
    tr.run()
    assert tr.agent.updates > 0 and all(b.size > 0 for b in tr.bufs.values())
    import pytest
    with pytest.raises(ValueError):
        MultiTaskTrainer(TASKS, build_scheduler("uniform", 2),
                         TrainerConfig(**{**CFG.__dict__, "replay_mode": "nope"}), 0, str(tmp_path / "x"))
