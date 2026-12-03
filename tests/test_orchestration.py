import json
import os
import sys

sys.path.insert(0, "scripts")

from run_sweep import plan

from src.utils.checkpoints import is_done, mark_done, prune_checkpoints
from src.utils.manifest import build_manifest, write_manifest


def test_manifest_records_environment_and_config(tmp_path):
    m = write_manifest(str(tmp_path / "m.json"), {"seed": 3})
    assert m["config"] == {"seed": 3} and m["packages"]["torch"] and "git_dirty" in m
    assert json.load(open(tmp_path / "m.json"))["config"]["seed"] == 3
    assert build_manifest({})["python"].count(".") == 2


def test_done_marker_and_pruning(tmp_path):
    d = str(tmp_path)
    assert not is_done(d)
    mark_done(d, {"a": 1})
    assert is_done(d)
    for i in range(3):
        p = tmp_path / f"c{i}.pt"
        p.write_text("x")
        os.utime(p, (i + 1, i + 1))
    removed = prune_checkpoints(d, keep=1)
    assert sorted(os.path.basename(r) for r in removed) == ["c0.pt", "c1.pt"]
    assert (tmp_path / "c2.pt").exists()
    assert len(prune_checkpoints(d, keep=0)) == 1


def test_sweep_plan_skips_finished_runs(tmp_path):
    root = str(tmp_path)
    mark_done(f"{root}/e/uniform_s0") if os.makedirs(f"{root}/e/uniform_s0") is None else None
    jobs = plan("e", ["uniform", "random"], [0, 1], ["trainer.total_steps=10"], out_root=root)
    assert len(jobs) == 4 and sum(j["done"] for j in jobs) == 1
    j = next(j for j in jobs if j["out"].endswith("random_s1"))
    assert "scheduler=random" in j["cmd"] and "seed=1" in j["cmd"] and "trainer.total_steps=10" in j["cmd"]
