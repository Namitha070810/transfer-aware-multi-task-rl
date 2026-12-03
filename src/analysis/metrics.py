"""Standard evaluation metrics (synopsis: success rate, cumulative reward, sample efficiency,
training time, cross-task performance) computed from a trainer log, plus seed aggregation.

All numbers come from the deterministic-policy evaluations the trainer logs after every chunk.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats


def run_metrics(df: pd.DataFrame, tasks: list[str], thresholds=(0.5, 0.8)) -> dict:
    """One run -> flat dict of numbers. `df` is the trainer log (row 0 = step-0 evaluation)."""
    S = df[[f"success_{t}" for t in tasks]].to_numpy()
    R = df[[f"return_{t}" for t in tasks]].to_numpy()
    step = df["step"].to_numpy(dtype=float)
    mean_s = S.mean(1)
    last = slice(-3, None)                                   # smooth the end point over 3 evaluations
    out = {
        "final_success": float(S[last].mean()),
        "worst_task_final_success": float(S[last].mean(0).min()),
        "final_return": float(R[last].mean()),
        "auc_success": float(np.trapezoid(mean_s, step) / max(step[-1] - step[0], 1.0)),
        "total_steps": int(step[-1]),
        "wall_min": float(df["wall_s"].iloc[-1] / 60),
        "mean_train_sps": float(df["sps"][df["sps"] > 0].mean()) if (df["sps"] > 0).any() else float("nan"),
        "sched_overhead_pct": float(100 * df["sched_s"].sum() / max(df["wall_s"].iloc[-1], 1e-9)),
        "forgetting": float(np.mean(S.max(0) - S[-1])),       # peak minus final, mean over tasks
    }
    for thr in thresholds:
        hit = np.where(mean_s >= thr)[0]
        out[f"steps_to_{int(thr * 100)}pct"] = float(step[hit[0]]) if len(hit) else float("nan")
    for i, t in enumerate(tasks):
        out[f"final_success_{t}"] = float(S[last, i].mean())
        out[f"final_return_{t}"] = float(R[last, i].mean())
    if "steps_on_task" in df.columns and isinstance(df["steps_on_task"].iloc[-1], str):
        alloc = np.array(json.loads(df["steps_on_task"].iloc[-1]), dtype=float)
        if alloc.sum() > 0:
            for i, t in enumerate(tasks):
                out[f"step_share_{t}"] = float(alloc[i] / alloc.sum())
    return out


def iqm(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(stats.trim_mean(x, 0.25)) if len(x) else float("nan")


def bootstrap_ci(x, stat=np.mean, n_boot: int = 5000, level: float = 0.95, seed: int = 0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(x, len(x))) for _ in range(n_boot)]
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def aggregate(per_seed: list[dict], keys: list[str]) -> pd.DataFrame:
    """Rows = metrics; columns = n, mean, std, iqm, ci_lo, ci_hi (95% bootstrap over seeds)."""
    rows = []
    for k in keys:
        v = np.array([m.get(k, np.nan) for m in per_seed], dtype=float)
        lo, hi = bootstrap_ci(v)
        rows.append({"metric": k, "n": int((~np.isnan(v)).sum()), "mean": np.nanmean(v) if (~np.isnan(v)).any() else np.nan,
                     "std": np.nanstd(v) if (~np.isnan(v)).any() else np.nan, "iqm": iqm(v), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


HEADLINE = ["final_success", "worst_task_final_success", "final_return", "auc_success",
            "steps_to_50pct", "steps_to_80pct", "forgetting", "wall_min", "sched_overhead_pct"]
