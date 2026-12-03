import numpy as np
import torch

from src.agents.sac import SACAgent, SACConfig

O, G, A = 6, 3, 4


def batch(rng, n=64, n_tasks=2, sign=True):
    task = rng.integers(0, n_tasks, n)
    goal = rng.uniform(-0.8, 0.8, (n, G)).astype(np.float32)
    act = rng.uniform(-1, 1, (n, A)).astype(np.float32)
    target = goal * np.where(task == 0, 1.0, -1.0)[:, None] if sign else goal
    reward = -((act[:, :3] - target) ** 2).sum(1)
    return {"obs": np.zeros((n, O), np.float32), "next_obs": np.zeros((n, O), np.float32),
            "goal": goal, "action": act, "reward": reward.astype(np.float32),
            "terminated": np.ones(n, np.float32), "task_idx": task}


def agent(n_tasks=2, **kw):
    torch.manual_seed(0)
    return SACAgent(SACConfig(obs_dim=O, n_tasks=n_tasks, hidden=64, **kw))


def obs_dict(goal, task, n_tasks=2):
    oh = np.zeros(n_tasks, np.float32)
    oh[task] = 1
    return {"observation": np.zeros(O, np.float32), "desired_goal": np.asarray(goal, np.float32),
            "task_onehot": oh}


def test_update_returns_finite_and_changes_params():
    ag, rng = agent(), np.random.default_rng(0)
    before = [p.clone() for p in ag.actor.parameters()]
    m = ag.update(batch(rng))
    assert all(np.isfinite(v) for v in m.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, ag.actor.parameters()))


def test_target_network_soft_update():
    ag, rng = agent(tau=0.5), np.random.default_rng(0)
    ag.update(batch(rng))
    for p, tp in zip(ag.critic.parameters(), ag.critic_target.parameters()):
        assert not torch.equal(p, tp)          # moved but not copied
    tau0 = agent(tau=0.0)
    old = [p.clone() for p in tau0.critic_target.parameters()]
    tau0.update(batch(rng))
    assert all(torch.equal(o, p) for o, p in zip(old, tau0.critic_target.parameters()))


def test_actions_bounded_and_deterministic_repeatable():
    ag = agent()
    o = obs_dict([0.1, 0.2, 0.3], 0)
    a1, a2 = ag.act(o, True), ag.act(o, True)
    assert np.allclose(a1, a2) and a1.shape == (A,) and np.abs(a1).max() <= 1.0
    assert not np.allclose(ag.act(o), ag.act(o))   # stochastic differs


def test_learns_task_conditioned_policy():
    """Same goal, opposite reward per task: only the task one-hot can disambiguate."""
    ag, rng = agent(lr=1e-3), np.random.default_rng(0)
    for _ in range(2500):
        ag.update(batch(rng, 128))
    goals = rng.uniform(-0.8, 0.8, (30, G))
    for task, sign in [(0, 1.0), (1, -1.0)]:
        err = np.mean([np.abs(ag.act(obs_dict(g, task), True)[:3] - sign * g).mean() for g in goals])
        assert err < 0.2, f"task {task}: mean abs error {err:.3f}"


def test_checkpoint_resume_is_identical(tmp_path):
    rng = np.random.default_rng(0)
    a = agent()
    a.update_normalizer(0, rng.normal(size=(50, O)), rng.normal(size=(50, G)))
    a.update(batch(rng))
    path = str(tmp_path / "ck.pt")
    a.save(path)
    b = agent()
    b.load(path)
    nxt = batch(rng)
    torch.manual_seed(7)
    ma = a.update(nxt)
    torch.manual_seed(7)
    mb = b.update(nxt)
    assert ma == mb
    for p, q in zip(a.actor.parameters(), b.actor.parameters()):
        assert torch.equal(p, q)
    assert np.allclose(a.norms[0].mean, b.norms[0].mean) and a.updates == b.updates == 2
