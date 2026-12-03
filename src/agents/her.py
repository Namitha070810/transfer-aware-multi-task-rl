"""Hindsight Experience Replay, 'future' strategy."""
import numpy as np


def future_relabel(achieved: np.ndarray, desired: np.ndarray, ep: np.ndarray, t: np.ndarray,
                   lens: np.ndarray, her_prob: float, rng: np.random.Generator):
    """Replace the desired goal of a random subset with a goal achieved later in the episode.

    achieved: (N, T+1, G) achieved goals per episode, index 0 is the reset state
    desired:  (N, G) desired goal per episode
    ep, t:    (B,) sampled episode and step indices; lens: (N,) episode lengths
    Returns (goals (B, G), mask (B,)) — mask marks relabelled rows.
    """
    goals = desired[ep].copy()
    mask = rng.random(len(ep)) < her_prob
    if mask.any():
        e, step, n = ep[mask], t[mask], lens[ep[mask]]
        future = step + 1 + np.floor(rng.random(len(e)) * (n - step)).astype(int)  # in (t, len]
        goals[mask] = achieved[e, future]
    return goals, mask
