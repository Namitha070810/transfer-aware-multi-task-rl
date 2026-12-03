import numpy as np
import pytest

from src.schedulers import build_scheduler
from src.schedulers.base import softmax_pick


def state(n=3, chunk=10, **kw):
    s = {"chunk": chunk, "difficulty": np.zeros(n), "lp_norm": np.zeros(n), "need": np.ones(n),
         "T": np.zeros((n, n)), "T_count": np.full(n, 10)}
    s.update(kw)
    return s


def picks(sched, st, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.bincount([sched.select(st, rng) for _ in range(n)], minlength=sched.n) / n


def test_uniform_is_round_robin():
    s = build_scheduler("uniform", 3)
    assert [s.select(state(chunk=c), None) for c in range(7)] == [0, 1, 2, 0, 1, 2, 0]


def test_random_covers_all_tasks():
    assert np.all(picks(build_scheduler("random", 3), state()) > 0.25)


def test_fixed_always_same_task():
    s = build_scheduler("fixed", 4, task=2)
    assert {s.select(state(4), None) for _ in range(5)} == {2}


@pytest.mark.parametrize("name", ["difficulty", "learning_progress", "transfer_aware"])
def test_adaptive_warmup_visits_each_task_once_first(name):
    s = build_scheduler(name, 3)
    rng = np.random.default_rng(0)
    assert [s.select(state(chunk=c), rng) for c in range(3)] == [0, 1, 2]


def test_difficulty_prefers_hardest():
    p = picks(build_scheduler("difficulty", 3), state(difficulty=np.array([0.1, 0.9, 0.2])))
    assert p.argmax() == 1 and p[1] > 0.6 and p.min() > 0.0      # exploration floor keeps all alive


def test_learning_progress_prefers_fastest_changing():
    p = picks(build_scheduler("learning_progress", 3), state(lp_norm=np.array([0.0, 0.2, 1.0])))
    assert p.argmax() == 2 and p.min() > 0.0


def test_softmax_pick_epsilon_floor():
    rng = np.random.default_rng(0)
    _, p = softmax_pick(np.array([100.0, 0.0]), 0.1, 0.2, rng)
    assert np.isclose(p.sum(), 1) and p[1] >= 0.1 - 1e-9


def test_transfer_aware_rewards_benefit_and_penalises_harm():
    T = np.zeros((3, 3))
    T[0, 2] = 0.2     # training task 0 helps task 2
    T[1, 2] = -0.2    # training task 1 hurts task 2
    st = state(T=T, need=np.array([0.0, 0.0, 1.0]))
    s = build_scheduler("transfer_aware", 3, alpha=0, beta=0, gamma=1, delta=1)
    sc = s.score(st)
    assert sc[0] > sc[2] > sc[1] and np.isclose(sc[0], 1.0) and np.isclose(sc[1], -1.0)


def test_transfer_aware_ignores_unreliable_sources():
    T = np.zeros((3, 3)); T[0, 2] = 0.5
    st = state(T=T, need=np.ones(3), T_count=np.array([0, 10, 10]))
    sc = build_scheduler("transfer_aware", 3, alpha=0, beta=0).score(st)
    assert np.allclose(sc, 0)


def test_transfer_aware_noise_does_not_get_amplified():
    T = np.zeros((2, 2)); T[0, 1] = 0.001           # far below `scale`
    st = state(2, T=T, need=np.ones(2))
    sc = build_scheduler("transfer_aware", 2, alpha=0, beta=0, scale=0.02).score(st)
    assert abs(sc[0]) < 0.1


def test_transfer_aware_zero_transfer_reduces_to_difficulty_plus_lp():
    st = state(difficulty=np.array([0.2, 0.8, 0.5]), lp_norm=np.array([1.0, 0.0, 0.5]))
    sc = build_scheduler("transfer_aware", 3, alpha=1, beta=2).score(st)
    assert np.allclose(sc, st["difficulty"] + 2 * st["lp_norm"])


def test_unknown_scheduler_rejected():
    with pytest.raises(KeyError):
        build_scheduler("nope", 3)
