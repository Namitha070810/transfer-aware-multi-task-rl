"""Scheduler interface and the four baselines (M6) sharing one softmax mechanism.

select(state, rng) -> task index. `state` is TaskMonitor.snapshot(). After a call, `last_scores`
holds the per-task scores used (for logging).
"""
import numpy as np


class Scheduler:
    name = "base"

    def __init__(self, n_tasks: int, **_):
        self.n = n_tasks
        self.last_scores = np.zeros(n_tasks)

    def select(self, state: dict, rng: np.random.Generator) -> int:
        raise NotImplementedError


class FixedScheduler(Scheduler):
    """Always trains one task (single-task runs, transfer pre-training and fine-tuning)."""
    name = "fixed"

    def __init__(self, n_tasks: int, task: int = 0, **kw):
        super().__init__(n_tasks)
        self.task = task

    def select(self, state, rng):
        return self.task


class RandomScheduler(Scheduler):
    name = "random"

    def select(self, state, rng):
        self.last_scores = np.full(self.n, 1.0 / self.n)
        return int(rng.integers(self.n))


class UniformScheduler(Scheduler):
    """Round robin."""
    name = "uniform"

    def select(self, state, rng):
        self.last_scores = np.full(self.n, 1.0 / self.n)
        return int(state["chunk"] % self.n)


def softmax_pick(scores: np.ndarray, temperature: float, epsilon: float, rng) -> tuple[int, np.ndarray]:
    z = scores / max(temperature, 1e-8)
    p = np.exp(z - z.max())
    p = (1 - epsilon) * p / p.sum() + epsilon / len(scores)
    return int(rng.choice(len(scores), p=p)), p


class ScoreScheduler(Scheduler):
    """Round-robin warm-up (one chunk per task, so every signal has data), then softmax over scores."""

    def __init__(self, n_tasks: int, temperature: float = 0.25, epsilon: float = 0.1, warmup: bool = True, **kw):
        super().__init__(n_tasks)
        self.temperature, self.epsilon, self.warmup = temperature, epsilon, warmup

    def score(self, state: dict) -> np.ndarray:
        raise NotImplementedError

    def select(self, state, rng):
        if self.warmup and state["chunk"] < self.n:
            self.last_scores = np.full(self.n, np.nan)
            return int(state["chunk"])
        self.last_scores = self.score(state)
        k, _ = softmax_pick(self.last_scores, self.temperature, self.epsilon, rng)
        return k


class DifficultyScheduler(ScoreScheduler):
    """Hard-first (after Cho et al., ICML 2024): prioritise the tasks with the highest difficulty."""
    name = "difficulty"

    def score(self, state):
        return state["difficulty"]


class LearningProgressScheduler(ScoreScheduler):
    """Prioritise tasks whose success is changing fastest (|slope|)."""
    name = "learning_progress"

    def score(self, state):
        return state["lp_norm"]
