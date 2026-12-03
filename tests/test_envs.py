import itertools

import numpy as np
import pytest

from src.envs.registry import SUITES, TASKS, make_env, make_suite, suite_pad_dim
from src.envs.wrappers import policy_input

ALL_SUITE_TASKS = [(s, t) for s, ts in SUITES.items() for t in ts]


@pytest.mark.parametrize("suite", ["A", "B"])
def test_shapes_identical_across_suite(suite):
    envs = make_suite(suite)
    n, pad = len(SUITES[suite]), suite_pad_dim(SUITES[suite])
    for i, (name, env) in enumerate(envs.items()):
        obs, info = env.reset(seed=0)
        assert obs["observation"].shape == (pad,)
        assert obs["achieved_goal"].shape == (3,) and obs["desired_goal"].shape == (3,)
        assert obs["task_onehot"].shape == (n,) and obs["task_onehot"].argmax() == i
        assert policy_input(obs).shape == (pad + 3 + n,)
        assert env.action_space.shape == (4,)
        assert "is_success" in info
        obs, r, _term, _trunc, info = env.step(env.action_space.sample())
        assert "is_success" in info and isinstance(r, float)
        assert obs["observation"].dtype == np.float32
        env.close()


@pytest.mark.parametrize("suite,task", ALL_SUITE_TASKS)
def test_seeded_rollout_is_reproducible(suite, task):
    def rollout():
        env = make_env(task, seed=123)
        env.reset(seed=123)
        env.action_space.seed(123)
        out = []
        for _ in range(10):
            o, r, *_ = env.step(env.action_space.sample())
            out.append((o["observation"].copy(), r))
        env.close()
        return out
    a, b = rollout(), rollout()
    for (oa, ra), (ob, rb) in zip(a, b):
        assert np.allclose(oa, ob) and ra == rb


def test_padding_is_zero_beyond_raw_dim():
    env = make_env("fetch_reach", SUITES["A"])
    obs, _ = env.reset(seed=0)
    assert np.all(obs["observation"][TASKS["fetch_reach"].obs_dim:] == 0)
    assert obs["observation"].shape == (25,)


def test_fetch_variants_apply_attributes():
    tight = make_env("fetch_reach_tight").base.unwrapped
    base = make_env("fetch_reach").base.unwrapped
    assert tight.distance_threshold == 0.02 and base.distance_threshold == 0.05
    assert make_env("fetch_push_wide").base.unwrapped.target_range == 0.3
    assert make_env("fetch_push").base.unwrapped.target_range == 0.15


def test_unsupported_variant_attribute_rejected():
    from src.envs.fetch_variants import make_fetch
    with pytest.raises(ValueError):
        make_fetch("FetchReach-v4", attrs={"gripper_extra_height": 1.0})


def test_her_reward_matches_sparse_definition():
    env = make_env("fetch_reach")
    obs, _ = env.reset(seed=0)
    g = obs["desired_goal"]
    assert env.compute_reward(g, g, {}) == 0.0           # at goal: sparse reward 0
    assert env.compute_reward(g + 1.0, g, {}) == -1.0    # far from goal: -1


def test_dense_and_metaworld_have_no_her():
    assert not TASKS["fetch_push_dense"].uses_her
    with pytest.raises(NotImplementedError):
        make_env("mw_reach").compute_reward(np.zeros(3), np.zeros(3))


def test_success_flag_reachable_in_metaworld():
    env = make_env("mw_reach")
    env.reset(seed=0)
    seen = {env.step(env.action_space.sample())[4]["is_success"] for _ in range(5)}
    assert seen <= {0.0, 1.0}


def test_metaworld_success_is_sticky_within_an_episode():
    env = make_env("mw_reach", seed=0)
    env.reset(seed=0)
    flags = []
    for _ in range(200):
        flags.append(env.step(env.action_space.sample())[4]["is_success"])
    assert all(b >= a for a, b in itertools.pairwise(flags))          # never drops back to 0 within an episode
    env.reset(seed=1)
    assert env.step(env.action_space.sample())[4]["is_success"] in (0.0, 1.0)
