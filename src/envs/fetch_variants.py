"""Fetch task variants.

gymnasium-robotics 1.4.2 rejects distance_threshold/target_range/obj_range in gym.make
(see docs/DECISIONS.md D10), so variants are applied as attributes on the unwrapped env.
"""
import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

# attributes that may be overridden on an unwrapped Fetch env
ALLOWED_ATTRS = ("distance_threshold", "target_range", "obj_range")


def make_fetch(env_id: str, reward_type: str = "sparse", attrs: dict | None = None,
               **render_kwargs) -> gym.Env:
    env = gym.make(env_id, reward_type=reward_type, **render_kwargs)
    for key, value in (attrs or {}).items():
        if key not in ALLOWED_ATTRS:
            raise ValueError(f"unsupported Fetch attribute: {key}")
        if not hasattr(env.unwrapped, key):
            raise AttributeError(f"{env_id} has no attribute {key}")
        setattr(env.unwrapped, key, value)
    return env
