"""M0 smoke test: import stack, step Fetch + Meta-World, report simulator speed."""
import time

import gymnasium as gym
import gymnasium_robotics
import mujoco
import torch

gym.register_envs(gymnasium_robotics)
print("mujoco", mujoco.__version__, "| torch", torch.__version__, "| gymnasium", gym.__version__)


def speed(env, n=2000):
    env.reset(seed=0)
    t = time.time()
    for _ in range(n):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    return n / (time.time() - t)


for name in ["FetchReach-v4", "FetchPush-v4", "FetchPickAndPlace-v4", "FetchSlide-v4"]:
    env = gym.make(name)
    obs, _ = env.reset(seed=0)
    print(f"{name}: obs={obs['observation'].shape} goal={obs['desired_goal'].shape} "
          f"act={env.action_space.shape} | {speed(env):.0f} steps/s")
    env.close()

env = gym.make("Meta-World/MT1", env_name="reach-v3")
obs, _ = env.reset(seed=0)
print(f"MetaWorld reach-v3: obs={obs.shape} act={env.action_space.shape} | {speed(env):.0f} steps/s")
env.close()
print("SMOKE OK")
