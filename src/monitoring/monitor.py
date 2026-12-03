"""M5: turn per-chunk evaluations into the signals schedulers use.

Signals per task:
  success_ema  mean of the last two evaluated success rates (less noisy than the latest)
  lp           slope of success over the last `window` evaluations, per chunk (signed)
  lp_norm      |lp| scaled to [0, 1] across tasks (|lp| also flags forgetting)
  difficulty   blend of a calibration prior (1 - final success from M3) and current failure rate
  need         1 - success_ema: how much a task still has to gain
"""
import numpy as np


def learning_progress(history: np.ndarray, window: int) -> np.ndarray:
    """Least-squares slope of each column over the last `window` rows (0 if fewer than 3 rows)."""
    h = history[-window:]
    if len(h) < 3:
        return np.zeros(history.shape[1])
    x = np.arange(len(h), dtype=float)
    x -= x.mean()
    return (x[:, None] * (h - h.mean(0))).sum(0) / (x ** 2).sum()


class TaskMonitor:
    def __init__(self, tasks: list[str], window: int = 5, prior: dict | None = None,
                 prior_weight: float = 0.3, lp_floor: float = 0.01):
        self.tasks, self.n = tasks, len(tasks)
        self.window, self.prior_weight, self.lp_floor = window, prior_weight, lp_floor
        self.prior = np.array([(prior or {}).get(t, 0.5) for t in tasks], dtype=float)
        self.succ_hist: list[np.ndarray] = []
        self.ret_hist: list[np.ndarray] = []
        self.visits = np.zeros(self.n, dtype=int)
        self.steps_on_task = np.zeros(self.n, dtype=int)
        self.chunk = 0

    def record(self, success: np.ndarray, returns: np.ndarray, chosen: int | None = None,
               steps: int = 0) -> None:
        """Add one evaluation of all tasks. `chosen` is the task trained since the last evaluation."""
        self.succ_hist.append(np.asarray(success, dtype=float))
        self.ret_hist.append(np.asarray(returns, dtype=float))
        if chosen is not None and chosen >= 0:
            self.visits[chosen] += 1
            self.steps_on_task[chosen] += steps
            self.chunk += 1

    @property
    def latest_success(self) -> np.ndarray:
        return self.succ_hist[-1].copy() if self.succ_hist else np.zeros(self.n)

    def snapshot(self, transfer: np.ndarray | None = None, transfer_count: np.ndarray | None = None) -> dict:
        if self.succ_hist:
            hist = np.array(self.succ_hist)
            ema = hist[-2:].mean(0)
            lp = learning_progress(hist, self.window)
            ret = self.ret_hist[-1]
        else:
            ema, lp, ret = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
        abs_lp = np.abs(lp)
        w = self.prior_weight
        return {"chunk": self.chunk, "success": self.latest_success, "success_ema": ema, "return": ret,
                "lp": lp, "abs_lp": abs_lp, "lp_norm": abs_lp / max(abs_lp.max(), self.lp_floor),
                "difficulty": w * self.prior + (1 - w) * (1 - ema), "need": 1 - ema,
                "visits": self.visits.copy(), "steps_on_task": self.steps_on_task.copy(),
                "T": transfer if transfer is not None else np.zeros((self.n, self.n)),
                "T_count": transfer_count if transfer_count is not None else np.zeros(self.n, dtype=int)}
