"""M7(b): online directional transfer estimate T_hat[k, j].

After a chunk of training on task k, the change in evaluated success on every other task j is
evidence of transfer k -> j. Entries are kept as an exponential moving average. The estimator
reuses the evaluation the trainer already performs, so it costs no extra environment steps.
"""
import numpy as np


class OnlineTransfer:
    def __init__(self, n_tasks: int, ema: float = 0.3):
        self.n, self.ema = n_tasks, ema
        self.T = np.zeros((n_tasks, n_tasks))
        self.count = np.zeros(n_tasks, dtype=int)   # chunks seen per source task

    def update(self, source: int, before: np.ndarray, after: np.ndarray) -> None:
        if source < 0:
            return
        delta = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
        delta[source] = 0.0                       # the diagonal is learning progress, not transfer
        if self.count[source] == 0:
            self.T[source] = delta
        else:
            self.T[source] = (1 - self.ema) * self.T[source] + self.ema * delta
        self.count[source] += 1

    def matrix(self) -> np.ndarray:
        return self.T.copy()

    def counts(self) -> np.ndarray:
        return self.count.copy()


class StaticTransfer:
    """Frozen matrix (e.g. the offline matrix from M7a) with the same interface."""

    def __init__(self, matrix: np.ndarray):
        self.T = np.asarray(matrix, dtype=float)
        self.n = self.T.shape[0]

    def update(self, source, before, after) -> None:
        pass

    def matrix(self) -> np.ndarray:
        return self.T.copy()

    def counts(self) -> np.ndarray:
        return np.full(self.n, 10 ** 6)   # treated as fully reliable
