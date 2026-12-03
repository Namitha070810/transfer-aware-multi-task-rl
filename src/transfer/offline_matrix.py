"""M7(a): offline pairwise directional transfer matrix.

For each ordered pair (source i, target j) and seed s:
  1. pre-train on i (K_SRC[i] steps)                         -> checkpoint, cached per (i, s)
  2. fine-tune on j for B_TGT[j] steps starting from it      -> curve_transfer
  3. train on j from scratch for B_TGT[j] steps, same seed   -> curve_scratch
T(i->j) = AUC_j[transfer] - AUC_j[scratch], where AUC is the mean evaluated success on j over the
fine-tuning evaluations (steps > 0). Range [-1, 1]; > 0 = positive transfer. Paired by seed.
Also reported: jumpstart (success on j at step 0) and final-success gain.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from src.agents.sac import SACAgent, SACConfig
from src.envs.registry import SUITES, suite_pad_dim
from src.schedulers import build_scheduler
from src.training.multitask_trainer import MultiTaskTrainer, TrainerConfig

# Per-suite budgets (steps). A4 = Fetch (D20); B4 = Meta-World, sized from the M3 calibration: pre-train about
# the steps a task needs to reach 90% alone, fine-tune about 1.5x that.
SETUPS = {
    "A4": {"suite": "A4", "root": "results/transfer", "eval_episodes": 20,
           "K_SRC": {"fetch_reach": 10_000, "fetch_reach_tight": 15_000, "fetch_push": 200_000, "fetch_push_wide": 200_000},
           "B_TGT": {"fetch_reach": 15_000, "fetch_reach_tight": 20_000, "fetch_push": 150_000, "fetch_push_wide": 150_000},
           "EVAL_EVERY": {"fetch_reach": 2_500, "fetch_reach_tight": 2_500, "fetch_push": 10_000, "fetch_push_wide": 10_000}},
    "B4": {"suite": "B4", "root": "results/transfer_b4", "eval_episodes": 10,
           "K_SRC": {"mw_drawer-close": 20_000, "mw_door-open": 60_000, "mw_reach": 60_000, "mw_button-press-topdown": 140_000},
           "B_TGT": {"mw_drawer-close": 30_000, "mw_door-open": 90_000, "mw_reach": 90_000, "mw_button-press-topdown": 150_000},
           "EVAL_EVERY": {"mw_drawer-close": 5_000, "mw_door-open": 10_000, "mw_reach": 10_000, "mw_button-press-topdown": 10_000}},
}
SUITE = "A4"
TASKS = SUITES[SUITE]
K_SRC, B_TGT, EVAL_EVERY = (SETUPS[SUITE][k] for k in ("K_SRC", "B_TGT", "EVAL_EVERY"))
ROOT = SETUPS[SUITE]["root"]
EVAL_EPISODES = SETUPS[SUITE]["eval_episodes"]


def use_setup(name: str) -> None:
    """Switch the module to a suite setup (A4 default, or B4)."""
    global SUITE, TASKS, K_SRC, B_TGT, EVAL_EVERY, ROOT, EVAL_EPISODES
    cfg = SETUPS[name]
    SUITE, TASKS, ROOT, EVAL_EPISODES = name, SUITES[cfg["suite"]], cfg["root"], cfg["eval_episodes"]
    K_SRC, B_TGT, EVAL_EVERY = cfg["K_SRC"], cfg["B_TGT"], cfg["EVAL_EVERY"]


def _dir(kind: str, src: str, tgt: str, seed: int) -> str:
    return f"{ROOT}/{kind}/{src}__{tgt}__s{seed}"


def jobs(seeds: list[int]) -> tuple[list[dict], list[dict]]:
    """(phase 1: pretrain + scratch, phase 2: transfer fine-tunes that need a phase-1 checkpoint)."""
    p1, p2 = [], []
    for s in seeds:
        for t in TASKS:
            p1.append({"kind": "pretrain", "src": t, "tgt": t, "seed": s})
            p1.append({"kind": "scratch", "src": "none", "tgt": t, "seed": s})
        for i in TASKS:
            for j in TASKS:
                if i != j:
                    p2.append({"kind": "transfer", "src": i, "tgt": j, "seed": s})
    for j in p1 + p2:
        j["setup"] = SUITE
    return p1, p2


def run_job(job: dict) -> str:
    if job.get("setup", SUITE) != SUITE:      # spawned workers start from the A4 defaults
        use_setup(job["setup"])
    kind, src, tgt, seed = job["kind"], job["src"], job["tgt"], job["seed"]
    out = _dir(kind, src, tgt, seed)
    if os.path.exists(f"{out}/done.json"):
        return out
    n, pad = len(TASKS), suite_pad_dim(TASKS)
    if kind == "pretrain":
        focus, total, agent, start = src, K_SRC[src], None, 1000
    else:
        focus, total, start = tgt, B_TGT[tgt], 1000
        agent = None
        if kind == "transfer":
            agent = SACAgent(SACConfig(obs_dim=pad, n_tasks=n))
            agent.load(f"{_dir('pretrain', src, src, seed)}/final.pt")
            start = 0                       # the pre-trained policy explores; no random warm-up
    cfg = TrainerConfig(total_steps=total, chunk_steps=EVAL_EVERY[focus], eval_episodes=EVAL_EPISODES, start_steps=start)
    sched = build_scheduler("fixed", n, task=TASKS.index(focus))
    tr = MultiTaskTrainer(TASKS, sched, cfg, seed, out, agent=agent)
    tr.run(save_final=(kind == "pretrain"))
    json.dump(job, open(f"{out}/done.json", "w"))
    return out


def _curve(kind, src, tgt, seed) -> pd.DataFrame:
    return pd.read_csv(f"{_dir(kind, src, tgt, seed)}/log.csv")


def cell_metrics(src: str, tgt: str, seed: int) -> dict:
    tr, sc = _curve("transfer", src, tgt, seed), _curve("scratch", "none", tgt, seed)
    col = f"success_{tgt}"
    a_t, a_s = tr[tr.step > 0][col].mean(), sc[sc.step > 0][col].mean()
    return {"source": src, "target": tgt, "seed": seed, "auc_transfer": a_t, "auc_scratch": a_s,
            "T": a_t - a_s, "jumpstart": tr[col].iloc[0] - sc[col].iloc[0],
            "final_gain": tr[col].tail(2).mean() - sc[col].tail(2).mean()}


def summarize(seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-seed long table, per-pair summary with 95% t-interval and significance flag)."""
    rows = [cell_metrics(i, j, s) for s in seeds for i in TASKS for j in TASKS if i != j]
    cells = pd.DataFrame(rows)
    out = []
    for (i, j), g in cells.groupby(["source", "target"], sort=False):
        x = g["T"].to_numpy()
        m, sd = x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan
        half = stats.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x)) if len(x) > 1 else np.nan
        sig = bool(len(x) > 1 and (m - half > 0 or m + half < 0))
        out.append({"source": i, "target": j, "n_seeds": len(x), "T_mean": m, "T_std": sd,
                    "ci_lo": m - half, "ci_hi": m + half, "significant": sig,
                    "direction": "positive" if sig and m > 0 else "negative" if sig else "none",
                    "jumpstart_mean": g["jumpstart"].mean(), "final_gain_mean": g["final_gain"].mean(),
                    "auc_transfer_mean": g["auc_transfer"].mean(), "auc_scratch_mean": g["auc_scratch"].mean()})
    return cells, pd.DataFrame(out)


def to_matrix(summary: pd.DataFrame, tasks: list[str] | None = None) -> np.ndarray:
    tasks = TASKS if tasks is None else tasks     # TASKS is switched by use_setup, so no import-time default
    M = np.zeros((len(tasks), len(tasks)))
    for r in summary.itertuples():
        M[tasks.index(r.source), tasks.index(r.target)] = r.T_mean
    return M


def compare_matrices(online: np.ndarray, offline: np.ndarray) -> dict:
    """Spearman rank correlation of off-diagonal entries (H3: online estimate vs offline ground truth)."""
    mask = ~np.eye(len(offline), dtype=bool)
    rho, p = stats.spearmanr(online[mask], offline[mask])
    return {"spearman_rho": float(rho), "p_value": float(p), "n_pairs": int(mask.sum())}
