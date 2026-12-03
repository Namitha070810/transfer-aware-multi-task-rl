"""Task registry: task name -> spec, plus suite definitions and the make_env factory."""
from dataclasses import dataclass, field

from src.envs.fetch_variants import make_fetch
from src.envs.metaworld_adapter import make_metaworld
from src.envs.wrappers import MultiTaskEnv


@dataclass(frozen=True)
class TaskSpec:
    name: str
    kind: str                       # "fetch" | "metaworld"
    env_id: str                     # gym id (fetch) or Meta-World env_name
    reward_type: str = "sparse"     # fetch only
    attrs: dict = field(default_factory=dict)   # fetch variant overrides
    obs_dim: int = 0                # raw observation size, used for padding

    @property
    def uses_her(self) -> bool:
        return self.kind == "fetch" and self.reward_type == "sparse"


TASKS: dict[str, TaskSpec] = {
    # --- Suite A: Fetch (obs dims verified in M0 smoke test: Reach 10, others 25) ---
    "fetch_reach": TaskSpec("fetch_reach", "fetch", "FetchReach-v4", obs_dim=10),
    "fetch_reach_tight": TaskSpec("fetch_reach_tight", "fetch", "FetchReach-v4",
                                  attrs={"distance_threshold": 0.02}, obs_dim=10),
    "fetch_push": TaskSpec("fetch_push", "fetch", "FetchPush-v4", obs_dim=25),
    "fetch_push_wide": TaskSpec("fetch_push_wide", "fetch", "FetchPush-v4",
                                attrs={"target_range": 0.3}, obs_dim=25),
    "fetch_pickplace": TaskSpec("fetch_pickplace", "fetch", "FetchPickAndPlace-v4", obs_dim=25),
    "fetch_slide": TaskSpec("fetch_slide", "fetch", "FetchSlide-v4", obs_dim=25),
    # dense-reward fallbacks (plan section 11: used if sparse tasks do not learn)
    "fetch_push_dense": TaskSpec("fetch_push_dense", "fetch", "FetchPush-v4",
                                 reward_type="dense", obs_dim=25),
    "fetch_pickplace_dense": TaskSpec("fetch_pickplace_dense", "fetch", "FetchPickAndPlace-v4",
                                      reward_type="dense", obs_dim=25),
    # --- Suite B: Meta-World subset (39-D obs) ---
    **{f"mw_{n}": TaskSpec(f"mw_{n}", "metaworld", f"{n}-v3", obs_dim=39)
       for n in ["reach", "push", "pick-place", "door-open", "drawer-close", "button-press-topdown"]},
}

SUITES: dict[str, list[str]] = {
    # Suite A without PickAndPlace (not calibrated, see docs/DECISIONS.md D14/D15): the working set
    "A4": ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"],
    "A": ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide", "fetch_pickplace"],
    # Meta-World tasks that learn within 200k steps (M3 calibration), graded by speed
    "B4": ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"],
    "B": ["mw_reach", "mw_push", "mw_pick-place", "mw_door-open", "mw_drawer-close",
          "mw_button-press-topdown"],
}


def suite_pad_dim(tasks: list[str]) -> int:
    return max(TASKS[t].obs_dim for t in tasks)


def make_env(task: str, tasks: list[str] | None = None, seed: int | None = None, **render_kwargs) -> MultiTaskEnv:
    """Build one task wrapped in the uniform interface.

    `tasks` is the ordered task list of the training run; it fixes the task one-hot size,
    the task's index in it, and the observation padding. Defaults to the task's own suite.
    `seed` must be given here for Meta-World reproducibility; Fetch uses reset(seed=...).
    `render_kwargs` (render_mode, width, height) go to the underlying environment, e.g. for demo videos.
    """
    spec = TASKS[task]
    if tasks is None:
        tasks = next(v for v in SUITES.values() if task in v)
    base = (make_fetch(spec.env_id, spec.reward_type, spec.attrs, **render_kwargs) if spec.kind == "fetch"
            else make_metaworld(spec.env_id, seed, **render_kwargs))
    return MultiTaskEnv(base, tasks.index(task), len(tasks), suite_pad_dim(tasks),
                        spec.uses_her, spec.kind == "metaworld")


def make_suite(name: str, seed: int | None = None) -> dict[str, MultiTaskEnv]:
    tasks = SUITES[name]
    return {t: make_env(t, tasks, seed) for t in tasks}
