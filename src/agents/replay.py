"""Per-task episode replay buffers with HER, and a multi-task wrapper."""
from collections.abc import Callable

import numpy as np

from src.agents.her import future_relabel

RewardFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class EpisodeBuffer:
    """Ring buffer of whole episodes (needed for HER). One buffer per task."""

    def __init__(self, capacity_eps: int, max_len: int, obs_dim: int, goal_dim: int, act_dim: int,
                 her_prob: float = 0.0, reward_fn: RewardFn | None = None):
        n, T = capacity_eps, max_len
        self.obs = np.zeros((n, T + 1, obs_dim), np.float32)
        self.ag = np.zeros((n, T + 1, goal_dim), np.float32)
        self.dg = np.zeros((n, goal_dim), np.float32)
        self.act = np.zeros((n, T, act_dim), np.float32)
        self.rew = np.zeros((n, T), np.float32)
        self.term = np.zeros((n, T), np.float32)
        self.lens = np.zeros(n, np.int64)
        self.capacity, self.max_len = n, T
        self.ptr, self.size = 0, 0
        self.her_prob, self.reward_fn = her_prob, reward_fn
        if her_prob > 0 and reward_fn is None:
            raise ValueError("HER needs a reward_fn")

    def add_episode(self, obs, ag, dg, act, rew, term) -> None:
        """obs/ag have length L+1 (include reset state); act/rew/term have length L."""
        L = len(act)
        if L == 0 or L > self.max_len:
            raise ValueError(f"episode length {L} outside 1..{self.max_len}")
        i = self.ptr
        self.obs[i, : L + 1], self.ag[i, : L + 1] = obs, ag
        self.dg[i] = dg
        self.act[i, :L], self.rew[i, :L], self.term[i, :L] = act, rew, term
        self.lens[i] = L
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator) -> dict:
        if self.size == 0:
            raise RuntimeError("buffer is empty")
        ep = rng.integers(0, self.size, batch)
        t = np.floor(rng.random(batch) * self.lens[ep]).astype(int)
        goal, mask = future_relabel(self.ag[: self.size], self.dg[: self.size], ep, t,
                                    self.lens[: self.size], self.her_prob, rng)
        ag_next = self.ag[ep, t + 1]
        rew = self.rew[ep, t].copy()
        if mask.any():
            rew[mask] = self.reward_fn(ag_next[mask], goal[mask])
        return {"obs": self.obs[ep, t], "next_obs": self.obs[ep, t + 1], "goal": goal,
                "action": self.act[ep, t], "reward": rew, "terminated": self.term[ep, t],
                "relabelled": mask}


class MultiTaskReplay:
    def __init__(self, buffers: dict[int, EpisodeBuffer]):
        self.buffers = buffers  # task_idx -> buffer

    def sample(self, batch: int, tasks: list[int], rng: np.random.Generator) -> dict:
        """Equal share per task in `tasks`; tasks with empty buffers are skipped."""
        tasks = [k for k in tasks if self.buffers[k].size > 0]
        if not tasks:
            raise RuntimeError("no non-empty buffers among requested tasks")
        shares = np.full(len(tasks), batch // len(tasks))
        shares[: batch % len(tasks)] += 1
        parts, idx = [], []
        for k, n in zip(tasks, shares):
            if n:
                parts.append(self.buffers[k].sample(int(n), rng))
                idx.append(np.full(int(n), k))
        out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        out["task_idx"] = np.concatenate(idx)
        return out

    def sample_weighted(self, batch: int, focus: int, rng: np.random.Generator, focus_share: float = 0.5) -> dict:
        """`focus_share` of the batch from the task just trained, the rest split evenly over the other
        non-empty tasks. Falls back to focus-only when no other task has data."""
        others = [k for k, b in self.buffers.items() if k != focus and b.size > 0]
        n_focus = batch if not others else int(round(batch * focus_share))
        parts = []
        if n_focus:
            p = self.buffers[focus].sample(n_focus, rng)
            p["task_idx"] = np.full(n_focus, focus)
            parts.append(p)
        if others and batch - n_focus:
            parts.append(self.sample(batch - n_focus, others, rng))
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
