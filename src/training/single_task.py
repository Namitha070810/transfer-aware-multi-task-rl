"""Single-task SAC(+HER) training loop used for M3 calibration.

Logs one CSV row per evaluation: step, wall time, deterministic-policy success and return on a
separately seeded eval env, plus recent training success and learner statistics.
"""
import csv
import os
import time
from collections import deque

import numpy as np
import torch

from src.agents.replay import EpisodeBuffer, MultiTaskReplay
from src.agents.sac import SACAgent, SACConfig
from src.envs.registry import TASKS, make_env

FIELDS = ["step", "wall_s", "eval_success", "eval_return", "train_success", "sps",
          "critic_loss", "q_mean", "alpha"]


def evaluate(agent: SACAgent, env, n_episodes: int, seed: int) -> tuple[float, float]:
    succ, rets = [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed + i)
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(agent.act(obs, deterministic=True))
            ret += r
            done = term or trunc
        succ.append(info["is_success"])
        rets.append(ret)
    return float(np.mean(succ)), float(np.mean(rets))


def run_single_task(task: str, total_steps: int, seed: int, out_dir: str, eval_every: int = 10_000,
                    eval_episodes: int = 20, utd: float = 1.0, batch_size: int = 256,
                    start_steps: int = 1000, her_prob: float = 0.8, save: bool = True) -> str:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    spec = TASKS[task]
    env = make_env(task, [task], seed=seed)
    eval_env = make_env(task, [task], seed=10_000 + seed)
    T = env.base.spec.max_episode_steps
    pad = env.pad_dim
    use_her = spec.uses_her and her_prob > 0

    buf = EpisodeBuffer(total_steps // T + 10, T, pad, 3, env.action_space.shape[0],
                        her_prob if use_her else 0.0,
                        (lambda ag, dg: env.compute_reward(ag, dg, {})) if use_her else None)
    replay = MultiTaskReplay({0: buf})
    agent = SACAgent(SACConfig(obs_dim=pad, n_tasks=1))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"custom_seed{seed}.csv")
    f = open(path, "w", newline="")
    writer = csv.DictWriter(f, FIELDS)
    writer.writeheader()

    steps, t0, last_metrics = 0, time.time(), {}
    train_succ = deque(maxlen=20)
    next_eval = eval_every
    t_log, s_log = t0, 0
    while steps < total_steps:
        obs, info = env.reset(seed=seed * 100_000 + steps)
        o, ag, acts, rews, terms = [obs["observation"]], [obs["achieved_goal"]], [], [], []
        dg = obs["desired_goal"]
        done = False
        while not done:
            a = env.action_space.sample() if steps < start_steps else agent.act(obs)
            obs, r, term, trunc, info = env.step(a)
            o.append(obs["observation"]); ag.append(obs["achieved_goal"])
            acts.append(a); rews.append(r); terms.append(float(term))
            done = term or trunc
            steps += 1
        train_succ.append(info["is_success"])
        buf.add_episode(np.array(o), np.array(ag), dg, np.array(acts), np.array(rews), np.array(terms))
        agent.update_normalizer(0, np.array(o), np.tile(dg, (len(o), 1)))
        agent.update_normalizer(0, np.array(o), np.array(ag))  # relabelled goals look like achieved goals
        if steps >= start_steps:
            for _ in range(int(round(utd * len(acts)))):
                last_metrics = agent.update(replay.sample(batch_size, [0], rng))
        if steps >= next_eval or steps >= total_steps:
            next_eval += eval_every
            sr, ret = evaluate(agent, eval_env, eval_episodes, seed=10_000 * (seed + 1))
            now = time.time()
            writer.writerow({"step": steps, "wall_s": round(now - t0, 1), "eval_success": sr,
                             "eval_return": ret, "train_success": float(np.mean(train_succ)),
                             "sps": round((steps - s_log) / (now - t_log), 1),
                             "critic_loss": last_metrics.get("critic_loss", ""),
                             "q_mean": last_metrics.get("q_mean", ""),
                             "alpha": last_metrics.get("alpha", "")})
            f.flush()
            t_log, s_log = now, steps
    f.close()
    if save:
        agent.save(os.path.join(out_dir, f"custom_seed{seed}.pt"))
    return path
