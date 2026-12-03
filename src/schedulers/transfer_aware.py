"""M8: transfer-aware scheduler.

score(k) = alpha * difficulty_k
         + beta  * lp_norm_k
         + gamma * benefit_k      benefit_k  = sum_j need_j * max( T[k,j], 0)  (helps needy tasks)
         - delta * penalty_k      penalty_k  = sum_j need_j * max(-T[k,j], 0)  (hurts needy tasks)

T is the measured directional transfer (online estimate or frozen offline matrix). Each transfer
entry is shrunk by min(1, count_k / min_count) so a source with little evidence gets little weight,
and benefit/penalty are divided by max(their max over k, scale) so they stay commensurate with the
[0, 1] difficulty and learning-progress terms without amplifying noise.
"""
import numpy as np

from src.schedulers.base import ScoreScheduler


class TransferAwareScheduler(ScoreScheduler):
    name = "transfer_aware"

    def __init__(self, n_tasks: int, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0,
                 delta: float = 1.0, min_count: int = 3, scale: float = 0.02, **kw):
        super().__init__(n_tasks, **kw)
        self.alpha, self.beta, self.gamma, self.delta = alpha, beta, gamma, delta
        self.min_count, self.scale = min_count, scale
        self.components = {}

    def transfer_terms(self, state: dict) -> tuple[np.ndarray, np.ndarray]:
        T, need = state["T"].copy(), state["need"]
        np.fill_diagonal(T, 0.0)
        reliability = np.minimum(1.0, state["T_count"] / max(self.min_count, 1))[:, None]
        T = T * reliability
        benefit = (np.maximum(T, 0.0) * need[None, :]).sum(1)
        penalty = (np.maximum(-T, 0.0) * need[None, :]).sum(1)
        benefit = benefit / max(benefit.max(), self.scale)
        penalty = penalty / max(penalty.max(), self.scale)
        return benefit, penalty

    def score(self, state):
        benefit, penalty = self.transfer_terms(state)
        self.components = {"difficulty": state["difficulty"], "lp_norm": state["lp_norm"],
                           "benefit": benefit, "penalty": penalty}
        return (self.alpha * state["difficulty"] + self.beta * state["lp_norm"]
                + self.gamma * benefit - self.delta * penalty)
