from src.schedulers.base import (
    DifficultyScheduler,
    FixedScheduler,
    LearningProgressScheduler,
    RandomScheduler,
    Scheduler,
    UniformScheduler,
)
from src.schedulers.transfer_aware import TransferAwareScheduler

REGISTRY = {
    "random": RandomScheduler,
    "uniform": UniformScheduler,
    "difficulty": DifficultyScheduler,
    "learning_progress": LearningProgressScheduler,
    "transfer_aware": TransferAwareScheduler,
    "fixed": FixedScheduler,
}


def build_scheduler(name: str, n_tasks: int, **params) -> Scheduler:
    """Scheduler by name; params are the scheduler's keyword arguments (see configs/scheduler)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown scheduler {name!r}; options: {sorted(REGISTRY)}")
    return REGISTRY[name](n_tasks, **params)
