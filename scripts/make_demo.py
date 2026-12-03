"""Record a rollout GIF of a trained single-task agent (M3 calibration checkpoints).
PYTHONPATH=. python scripts/make_demo.py --task mw_drawer-close --ckpt results/calibration/mw_drawer-close/custom_seed0.pt
Evaluates 10 seeded episodes with the deterministic policy, renders them, and saves the first successful one
(or the first episode if none succeeds) to demo/<task>.gif. Appends a row to reports/demo_rollouts.csv.
"""
import argparse
import csv
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from src.agents.sac import SACAgent, SACConfig
from src.envs.registry import make_env

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--episodes", type=int, default=10)
p.add_argument("--seed", type=int, default=777)
p.add_argument("--every", type=int, default=0, help="keep every n-th frame (default: auto)")
a = p.parse_args()

env = make_env(a.task, [a.task], seed=a.seed, render_mode="rgb_array", width=320, height=240)
agent = SACAgent(SACConfig(obs_dim=env.pad_dim, n_tasks=1))
agent.load(a.ckpt)
T = env.base.spec.max_episode_steps
every = a.every or max(1, T // 120)
runs = []
for ep in range(a.episodes):
    obs, info = env.reset(seed=a.seed + ep)
    frames, done, succ = [], False, 0.0
    while not done:
        obs, _, term, trunc, info = env.step(agent.act(obs, deterministic=True))
        frames.append(env.base.render())
        succ = max(succ, info["is_success"])
        done = term or trunc
    runs.append((succ, frames))
rate = float(np.mean([s for s, _ in runs]))
pick = next((i for i, (s, _) in enumerate(runs) if s > 0), 0)
succ, frames = runs[pick]
out = []
for k, fr in enumerate(frames):
    if k % every and k != len(frames) - 1:
        continue
    im = Image.fromarray(fr)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 320, 16], fill=(0, 0, 0))
    d.text((4, 2), f"{a.task}  step {k + 1}/{len(frames)}", fill=(255, 255, 255))
    if succ and k >= len(frames) - 1:
        d.rectangle([0, 224, 320, 240], fill=(0, 120, 0))
        d.text((4, 227), "episode succeeded", fill=(255, 255, 255))
    out.append(np.array(im))
os.makedirs("demo", exist_ok=True)
path = f"demo/{a.task}.gif"
imageio.mimsave(path, out, duration=1 / 12, loop=0)
os.makedirs("reports", exist_ok=True)
new = not os.path.exists("reports/demo_rollouts.csv")
with open("reports/demo_rollouts.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["task", "checkpoint", "success_rate_over_episodes", "episodes", "rendered_episode", "rendered_succeeded", "gif_frames", "gif_kb"])
    w.writerow([a.task, a.ckpt, round(rate, 3), a.episodes, pick, int(succ > 0), len(out), os.path.getsize(path) // 1024])
print(f"{a.task}: success rate {rate:.2f} over {a.episodes} episodes; wrote {path} ({len(out)} frames, {os.path.getsize(path) // 1024} KB)")
