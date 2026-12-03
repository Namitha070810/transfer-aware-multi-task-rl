import numpy as np
import pytest

from src.agents.her import future_relabel
from src.agents.normalizer import RunningNorm
from src.agents.replay import EpisodeBuffer, MultiTaskReplay

G, O, A, T = 3, 5, 4, 6


def reward_fn(ag, dg):
    return -(np.linalg.norm(ag - dg, axis=-1) > 0.05).astype(np.float32)


def make_episode(rng, L=T):
    obs = rng.normal(size=(L + 1, O)).astype(np.float32)
    ag = np.cumsum(rng.normal(size=(L + 1, G)), 0).astype(np.float32)   # all distinct
    dg = rng.normal(size=G).astype(np.float32)
    return obs, ag, dg, rng.uniform(-1, 1, (L, A)), reward_fn(ag[1:], np.tile(dg, (L, 1))), np.zeros(L)


def filled(n_eps=10, her=0.8, cap=20):
    rng = np.random.default_rng(0)
    b = EpisodeBuffer(cap, T, O, G, A, her, reward_fn)
    for _ in range(n_eps):
        b.add_episode(*make_episode(rng))
    return b


def test_next_obs_alignment_and_shapes():
    b = filled(her=0.0)
    s = b.sample(64, np.random.default_rng(1))
    assert s["obs"].shape == (64, O) and s["goal"].shape == (64, G) and s["action"].shape == (64, A)
    # every sampled (obs, next_obs) pair must be consecutive in some stored episode
    for o, n in zip(s["obs"][:20], s["next_obs"][:20]):
        hit = any(np.allclose(b.obs[e, t], o) and np.allclose(b.obs[e, t + 1], n)
                  for e in range(b.size) for t in range(b.lens[e]))
        assert hit


def test_her_goals_come_from_the_future_of_the_same_episode():
    b = filled(her=1.0)
    rng = np.random.default_rng(2)
    ep = rng.integers(0, b.size, 500)
    t = np.floor(rng.random(500) * b.lens[ep]).astype(int)
    goals, mask = future_relabel(b.ag[: b.size], b.dg[: b.size], ep, t, b.lens[: b.size], 1.0, rng)
    assert mask.all()
    for e, step, g in zip(ep, t, goals):
        future = b.ag[e, step + 1: b.lens[e] + 1]
        assert any(np.allclose(g, f) for f in future)


def test_her_probability_and_reward_recompute():
    b = filled(her=0.8)
    s = b.sample(4000, np.random.default_rng(3))
    assert abs(s["relabelled"].mean() - 0.8) < 0.03
    m = s["relabelled"]
    # relabelled rows: reward must equal the sparse reward of (achieved-after-step, new goal)
    for i in np.where(m)[0][:50]:
        e_candidates = [(e, t) for e in range(b.size) for t in range(b.lens[e])
                        if np.allclose(b.obs[e, t], s["obs"][i]) and np.allclose(b.act[e, t], s["action"][i])]
        e, t = e_candidates[0]
        assert s["reward"][i] == reward_fn(b.ag[e, t + 1][None], s["goal"][i][None])[0]


def test_no_her_keeps_original_goal_and_reward():
    b = filled(her=0.0, n_eps=3)
    s = b.sample(200, np.random.default_rng(4))
    assert not s["relabelled"].any()
    assert all(any(np.allclose(g, b.dg[e]) for e in range(b.size)) for g in s["goal"])


def test_ring_overwrite_and_validation():
    rng = np.random.default_rng(0)
    b = EpisodeBuffer(3, T, O, G, A, 0.0)
    for _ in range(5):
        b.add_episode(*make_episode(rng))
    assert b.size == 3 and b.ptr == 2
    with pytest.raises(ValueError):    # episode longer than max_len
        b.add_episode(np.zeros((T + 2, O)), np.zeros((T + 2, G)), np.zeros(G), np.zeros((T + 1, A)),
                      np.zeros(T + 1), np.zeros(T + 1))
    with pytest.raises(ValueError):
        EpisodeBuffer(3, T, O, G, A, 0.5, None)
    with pytest.raises(RuntimeError):
        EpisodeBuffer(3, T, O, G, A).sample(4, np.random.default_rng(0))


def test_multitask_sampling_splits_evenly_and_skips_empty():
    mt = MultiTaskReplay({0: filled(), 1: filled(), 2: EpisodeBuffer(5, T, O, G, A)})
    s = mt.sample(101, [0, 1, 2], np.random.default_rng(0))
    assert len(s["task_idx"]) == 101 and set(s["task_idx"]) == {0, 1}
    assert sorted([(s["task_idx"] == 0).sum(), (s["task_idx"] == 1).sum()]) == [50, 51]


def test_running_norm_matches_numpy():
    x = np.random.default_rng(0).normal(3.0, 2.0, (1000, 4))
    n = RunningNorm(4)
    for chunk in np.array_split(x, 7):
        n.update(chunk)
    assert np.allclose(n.mean, x.mean(0)) and np.allclose(n.std, x.std(0) + n.eps, atol=1e-3)
    assert np.abs(n.normalize(x)).max() <= 5.0


def test_weighted_sampling_shares():
    mt = MultiTaskReplay({0: filled(), 1: filled(), 2: filled()})
    s = mt.sample_weighted(100, focus=0, rng=np.random.default_rng(0), focus_share=0.5)
    counts = np.bincount(s["task_idx"], minlength=3)
    assert counts.tolist() == [50, 25, 25] and len(s["obs"]) == 100


def test_weighted_falls_back_to_focus_only_and_handles_extremes():
    mt = MultiTaskReplay({0: filled(), 1: EpisodeBuffer(5, T, O, G, A)})
    s = mt.sample_weighted(64, 0, np.random.default_rng(0))
    assert set(s["task_idx"]) == {0} and len(s["task_idx"]) == 64
    mt2 = MultiTaskReplay({0: filled(), 1: filled()})
    assert set(mt2.sample_weighted(40, 0, np.random.default_rng(0), focus_share=1.0)["task_idx"]) == {0}
    assert set(mt2.sample_weighted(40, 0, np.random.default_rng(0), focus_share=0.0)["task_idx"]) == {1}
