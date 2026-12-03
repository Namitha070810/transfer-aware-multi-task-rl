"""Actor and twin critic for SAC. Actions are assumed to lie in [-1, 1]."""
import torch
from torch import nn

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp(in_dim: int, hidden: int, out_dim: int, depth: int = 2) -> nn.Sequential:
    layers, d = [], in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = mlp(in_dim, hidden, 2 * act_dim)

    def forward(self, x, deterministic: bool = False):
        mean, log_std = self.net(x).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        # log-prob of the tanh-squashed Gaussian
        logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))).sum(-1)
        logp = logp - (2 * (torch.log(torch.tensor(2.0)) - u - nn.functional.softplus(-2 * u))).sum(-1)
        return a, logp


class TwinCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = mlp(in_dim + act_dim, hidden, 1)
        self.q2 = mlp(in_dim + act_dim, hidden, 1)

    def forward(self, x, a):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)
