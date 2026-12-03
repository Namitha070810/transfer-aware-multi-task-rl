"""Uniform multi-task interface.

Every task returns the same Dict observation so one network can act in all tasks:
  observation   float32 (pad_dim,)  raw observation, zero-padded
  achieved_goal float32 (3,)
  desired_goal  float32 (3,)
  task_onehot   float32 (n_tasks,)
and info["is_success"] is always present.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.envs.metaworld_adapter import goals_from_obs, success_from_info


class MultiTaskEnv(gym.Env):
    def __init__(self, base: gym.Env, task_index: int, n_tasks: int, pad_dim: int,
                 uses_her: bool, is_metaworld: bool):
        self.base = base
        self.task_index = task_index
        self.n_tasks = n_tasks
        self.pad_dim = pad_dim
        self.uses_her = uses_her
        self.is_metaworld = is_metaworld
        self._ever = 0.0
        self._onehot = np.zeros(n_tasks, dtype=np.float32)
        self._onehot[task_index] = 1.0
        self.action_space = base.action_space
        inf = np.inf
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-inf, inf, (pad_dim,), np.float32),
            "achieved_goal": spaces.Box(-inf, inf, (3,), np.float32),
            "desired_goal": spaces.Box(-inf, inf, (3,), np.float32),
            "task_onehot": spaces.Box(0.0, 1.0, (n_tasks,), np.float32),
        })

    def _convert(self, obs) -> dict:
        if self.is_metaworld:
            vec = np.asarray(obs, dtype=np.float32)
            achieved, desired = goals_from_obs(vec)
        else:
            vec = np.asarray(obs["observation"], dtype=np.float32)
            achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
            desired = np.asarray(obs["desired_goal"], dtype=np.float32)
        if vec.shape[0] > self.pad_dim:
            raise ValueError(f"observation {vec.shape[0]} larger than pad_dim {self.pad_dim}")
        padded = np.zeros(self.pad_dim, dtype=np.float32)
        padded[: vec.shape[0]] = vec
        return {"observation": padded, "achieved_goal": achieved,
                "desired_goal": desired, "task_onehot": self._onehot.copy()}

    def _success(self, info: dict) -> float:
        if self.is_metaworld:
            # Meta-World convention: an episode succeeds if the goal is reached at ANY step
            self._ever = max(self._ever, success_from_info(info))
            return self._ever
        return float(info.get("is_success", 0.0))

    def reset(self, *, seed=None, options=None):
        obs, info = self.base.reset(seed=seed, options=options)
        self._ever = 0.0
        info = dict(info)
        info["is_success"] = self._success(info)
        return self._convert(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.base.step(action)
        info = dict(info)
        info["is_success"] = self._success(info)
        return self._convert(obs), float(reward), terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """Goal-conditioned reward for HER relabelling (Fetch only)."""
        if not self.uses_her:
            raise NotImplementedError("compute_reward is only defined for HER (Fetch) tasks")
        return self.base.unwrapped.compute_reward(achieved_goal, desired_goal, info)

    def close(self):
        self.base.close()


def policy_input(obs: dict) -> np.ndarray:
    """Flat vector fed to the shared network: observation ++ desired_goal ++ task_onehot."""
    return np.concatenate([obs["observation"], obs["desired_goal"], obs["task_onehot"]])
