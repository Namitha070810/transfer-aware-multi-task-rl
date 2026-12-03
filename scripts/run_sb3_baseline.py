"""Stable-Baselines3 SAC+HER reference run, matched to the custom agent's hyperparameters.
Logs the same CSV schema (eval on a separately seeded env, deterministic policy).
PYTHONPATH=. python scripts/run_sb3_baseline.py --task fetch_reach --steps 30000 --seed 0
"""
import argparse
import csv
import os
import time

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.fetch_variants import make_fetch
from src.envs.registry import TASKS

gym.register_envs(gymnasium_robotics)
FIELDS = ["step", "wall_s", "eval_success", "eval_return", "train_success", "sps",
          "critic_loss", "q_mean", "alpha"]

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--steps", type=int, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--eval-every", type=int, default=10_000)
p.add_argument("--eval-episodes", type=int, default=20)
p.add_argument("--out", default="results/calibration")
a = p.parse_args()
torch.set_num_threads(1)
spec = TASKS[a.task]


def make():
    return make_fetch(spec.env_id, spec.reward_type, spec.attrs)


venv = VecNormalize(DummyVecEnv([make]), norm_obs=True, norm_reward=False, clip_obs=5.0)
venv.seed(a.seed)
eval_venv = VecNormalize(DummyVecEnv([make]), training=False, norm_obs=True, norm_reward=False, clip_obs=5.0)
eval_venv.seed(10_000 + a.seed)
model = SAC("MultiInputPolicy", venv, replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
            learning_rate=3e-4, batch_size=256, gamma=0.98, tau=0.05, learning_starts=1000,
            policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, device="cpu", verbose=0)

out_dir = f"{a.out}/{a.task}"
os.makedirs(out_dir, exist_ok=True)
f = open(f"{out_dir}/sb3_seed{a.seed}.csv", "w", newline="")
w = csv.DictWriter(f, FIELDS)
w.writeheader()
t0, t_log, s_log, steps = time.time(), time.time(), 0, 0
while steps < a.steps:
    n = min(a.eval_every, a.steps - steps)
    model.learn(n, reset_num_timesteps=False)
    steps += n
    eval_venv.obs_rms = venv.obs_rms
    succ, rets = [], []
    for _ in range(a.eval_episodes):
        obs, done, ret = eval_venv.reset(), False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, d, info = eval_venv.step(action)
            ret += float(r[0]); done = bool(d[0])
        succ.append(float(info[0].get("is_success", 0.0))); rets.append(ret)
    now = time.time()
    w.writerow({"step": steps, "wall_s": round(now - t0, 1), "eval_success": float(np.mean(succ)),
                "eval_return": float(np.mean(rets)), "train_success": "",
                "sps": round((steps - s_log) / (now - t_log), 1), "critic_loss": "", "q_mean": "", "alpha": ""})
    f.flush()
    t_log, s_log = now, steps
f.close()
print("done", f.name)
