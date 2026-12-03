"""Train the custom SAC(+HER) on one task. Example:
PYTHONPATH=. python scripts/run_single_task.py --task fetch_reach --steps 30000 --seed 0
"""
import argparse

from src.training.single_task import run_single_task

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--steps", type=int, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--eval-every", type=int, default=10_000)
p.add_argument("--eval-episodes", type=int, default=20)
p.add_argument("--utd", type=float, default=1.0)
p.add_argument("--out", default="results/calibration")
a = p.parse_args()
print(run_single_task(a.task, a.steps, a.seed, f"{a.out}/{a.task}", a.eval_every, a.eval_episodes, a.utd))
