"""Task-conditioned Soft Actor-Critic.

Network input = normalised(observation ++ goal) ++ task one-hot. One agent serves all tasks;
each task has its own running normaliser.
"""
import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch

from src.agents.networks import Actor, TwinCritic
from src.agents.normalizer import RunningNorm


@dataclass
class SACConfig:
    obs_dim: int          # padded observation size
    goal_dim: int = 3
    act_dim: int = 4
    n_tasks: int = 1
    hidden: int = 256
    lr: float = 3e-4
    gamma: float = 0.98
    tau: float = 0.05
    init_alpha: float = 1.0
    target_entropy: float | None = None   # default: -act_dim
    clip_obs: float = 5.0


class SACAgent:
    def __init__(self, cfg: SACConfig, device: str = "cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        in_dim = cfg.obs_dim + cfg.goal_dim + cfg.n_tasks
        self.actor = Actor(in_dim, cfg.act_dim, cfg.hidden).to(self.device)
        self.critic = TwinCritic(in_dim, cfg.act_dim, cfg.hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(np.log(cfg.init_alpha), dtype=torch.float32,
                                      device=self.device, requires_grad=True)
        self.target_entropy = cfg.target_entropy if cfg.target_entropy is not None else -float(cfg.act_dim)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)
        self.norms = [RunningNorm(cfg.obs_dim + cfg.goal_dim, cfg.clip_obs) for _ in range(cfg.n_tasks)]
        self.updates = 0

    # ---- input preparation -------------------------------------------------
    def update_normalizer(self, task_idx: int, obs: np.ndarray, goal: np.ndarray) -> None:
        obs = np.asarray(obs).reshape(-1, self.cfg.obs_dim)
        goal = np.asarray(goal).reshape(-1, self.cfg.goal_dim)
        self.norms[task_idx].update(np.concatenate([obs, goal], axis=1))

    def _inputs(self, obs: np.ndarray, goal: np.ndarray, task_idx: np.ndarray) -> torch.Tensor:
        x = np.concatenate([obs, goal], axis=1).astype(np.float32)
        for k in np.unique(task_idx):
            m = task_idx == k
            x[m] = self.norms[k].normalize(x[m])
        onehot = np.eye(self.cfg.n_tasks, dtype=np.float32)[task_idx]
        return torch.as_tensor(np.concatenate([x, onehot], axis=1), device=self.device)

    # ---- acting ------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = False) -> np.ndarray:
        k = int(np.argmax(obs["task_onehot"]))
        x = self._inputs(obs["observation"][None], obs["desired_goal"][None], np.array([k]))
        a, _ = self.actor(x, deterministic)
        return a[0].cpu().numpy()

    # ---- learning ----------------------------------------------------------
    def update(self, batch: dict) -> dict:
        """One SAC gradient step on a batch from MultiTaskReplay.sample (numpy dict)."""
        k = batch["task_idx"]
        x = self._inputs(batch["obs"], batch["goal"], k)
        x_next = self._inputs(batch["next_obs"], batch["goal"], k)
        to_t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=self.device)
        a, r, term = to_t(batch["action"]), to_t(batch["reward"]), to_t(batch["terminated"])
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            a_next, logp_next = self.actor(x_next)
            q_next = torch.min(*self.critic_target(x_next, a_next)) - alpha * logp_next
            y = r + self.cfg.gamma * (1.0 - term) * q_next
        q1, q2 = self.critic(x, a)
        critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        a_new, logp = self.actor(x)
        q_new = torch.min(*self.critic(x, a_new))
        actor_loss = (alpha * logp - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)
        self.updates += 1
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "alpha": self.log_alpha.exp().item(), "q_mean": q1.mean().item(),
                "entropy": -logp.mean().item()}

    # ---- checkpointing -----------------------------------------------------
    def state_dict(self) -> dict:
        return {"cfg": asdict(self.cfg), "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(), "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().clone(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "alpha_opt": self.alpha_opt.state_dict(),
                "norms": [n.state_dict() for n in self.norms], "updates": self.updates}

    def load_state_dict(self, s: dict) -> None:
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.critic_target.load_state_dict(s["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"])
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.critic_opt.load_state_dict(s["critic_opt"])
        self.alpha_opt.load_state_dict(s["alpha_opt"])
        for n, d in zip(self.norms, s["norms"]):
            n.load_state_dict(d)
        self.updates = s["updates"]

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str) -> None:
        self.load_state_dict(torch.load(path, weights_only=False))
