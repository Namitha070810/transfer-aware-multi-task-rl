"""Running mean/std observation normaliser (one instance per task)."""
import numpy as np


class RunningNorm:
    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-4):
        self.count = 0.0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.clip, self.eps = clip, eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.shape[0])
        n = x.shape[0]
        if n == 0:
            return
        bmean, bm2 = x.mean(0), ((x - x.mean(0)) ** 2).sum(0)
        delta, tot = bmean - self.mean, self.count + n
        self.mean = self.mean + delta * n / tot
        self.m2 = self.m2 + bm2 + delta ** 2 * self.count * n / tot
        self.count = tot

    @property
    def std(self) -> np.ndarray:
        var = self.m2 / max(self.count, 1.0)
        return np.sqrt(var) + self.eps

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean.copy(), "m2": self.m2.copy()}

    def load_state_dict(self, d: dict) -> None:
        self.count, self.mean, self.m2 = d["count"], d["mean"].copy(), d["m2"].copy()
