"""M2 integration check: random Fetch episodes -> per-task HER buffers -> SAC updates (1 thread)."""
import time

import numpy as np
import torch

from src.agents.replay import EpisodeBuffer, MultiTaskReplay
from src.agents.sac import SACAgent, SACConfig
from src.envs.registry import make_env, suite_pad_dim

torch.set_num_threads(1)
tasks = ["fetch_reach", "fetch_push"]
pad, rng = suite_pad_dim(tasks), np.random.default_rng(0)
envs = {t: make_env(t, tasks, seed=0) for t in tasks}
bufs = {}
for k, t in enumerate(tasks):
    env = envs[t]
    buf = EpisodeBuffer(2000, 50, pad, 3, 4, 0.8, lambda ag, dg, e=env: e.compute_reward(ag, dg, {}))
    mismatches = 0
    for ep in range(60):
        o, _ = env.reset(seed=ep)
        obs, ag, act, rew = [o["observation"]], [o["achieved_goal"]], [], []
        dg = o["desired_goal"]
        for _ in range(50):
            a = env.action_space.sample()
            o, r, *_ = env.step(a)
            obs.append(o["observation"]); ag.append(o["achieved_goal"]); act.append(a); rew.append(r)
        mismatches += int(not np.allclose(rew, env.compute_reward(np.array(ag[1:]), np.tile(dg, (50, 1)), {})))
        buf.add_episode(np.array(obs), np.array(ag), dg, np.array(act), np.array(rew), np.zeros(50))
    bufs[k] = buf
    print(f"{t}: 60 random episodes stored; env reward vs compute_reward mismatches: {mismatches}")

agent = SACAgent(SACConfig(obs_dim=pad, n_tasks=len(tasks)))
replay = MultiTaskReplay(bufs)
for k in bufs:
    agent.update_normalizer(k, bufs[k].obs[:60].reshape(-1, pad), np.repeat(bufs[k].dg[:60], 51, 0))
n, t0 = 300, time.time()
for _ in range(n):
    m = agent.update(replay.sample(256, [0, 1], rng))
dt = time.time() - t0
print(f"{n/dt:.0f} SAC updates/s (batch 256, 256x256 MLP, 1 thread); last metrics {m}")
o, _ = envs["fetch_push"].reset(seed=0)
print("act:", agent.act(o, True))
