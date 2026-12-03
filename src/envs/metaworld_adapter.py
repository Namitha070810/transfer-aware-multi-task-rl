"""Meta-World adapter: builds a single-task env and exposes goal/success uniformly."""
import gymnasium as gym
import metaworld  # noqa: F401  (registers Meta-World/* envs)
import numpy as np

# Meta-World 39-D observation layout: hand(3), gripper(1), object(7), ..., goal(last 3)
HAND = slice(0, 3)
OBJECT_POS = slice(4, 7)
GOAL = slice(36, 39)


def make_metaworld(env_name: str, seed: int | None = None, **render_kwargs) -> gym.Env:
    # Meta-World fixes its goal set from the seed given at construction time;
    # reset(seed=...) alone does NOT make episodes reproducible (docs/DECISIONS.md D12).
    return gym.make("Meta-World/MT1", env_name=env_name, seed=seed, **render_kwargs)


def goals_from_obs(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(achieved_goal, desired_goal) — informational only; Meta-World uses dense reward, no HER."""
    return obs[OBJECT_POS].astype(np.float32), obs[GOAL].astype(np.float32)


def success_from_info(info: dict) -> float:
    return float(info.get("success", 0.0))
