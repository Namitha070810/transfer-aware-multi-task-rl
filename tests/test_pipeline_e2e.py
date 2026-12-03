"""End to end on a tiny budget: sweep -> run_experiment -> metrics -> report, in a temporary folder."""
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTHONPATH": ROOT, "PYTHONWARNINGS": "ignore"}
TINY = ["suite=suite_a4", "trainer.total_steps=600", "trainer.chunk_steps=200", "trainer.eval_episodes=1",
        "trainer.start_steps=100", "trainer.utd=0.1", "trainer.batch_size=16", "trainer.replay_mode=weighted"]


@pytest.mark.slow
def test_sweep_to_report_pipeline(tmp_path):
    out = tmp_path / "runs"
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "run_sweep.py"), "--experiment", "e2e",
           "--schedulers", "uniform,transfer_aware", "--seeds", "0", "--parallel", "2",
           "--out-root", str(out), "--override", *TINY]
    r = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("ok ") == 2 and "FAILED" not in r.stdout
    assert not os.path.exists(os.path.join(ROOT, "results", "runs", "e2e"))   # nothing leaks into the repo
    for sched in ("uniform", "transfer_aware"):
        d = out / "e2e" / f"{sched}_s0"
        for f in ("log.csv", "log.parquet", "metrics.csv", "manifest.json", "done.json"):
            assert (d / f).exists(), (sched, f)
        assert 0.0 <= float(pd.read_csv(d / "metrics.csv").final_success.iloc[0]) <= 1.0
    # a second sweep must skip the finished runs
    r2 = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert "2 already done, 0 to run" in r2.stdout
    # reporting
    rep = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "report_metrics.py"), "--experiment", "e2e",
                          "--root", str(out), "--out", str(tmp_path / "reports")], cwd=ROOT, env=ENV,
                         capture_output=True, text=True)
    assert rep.returncode == 0, rep.stderr
    assert len(pd.read_csv(tmp_path / "reports" / "e2e_runs.csv")) == 2
