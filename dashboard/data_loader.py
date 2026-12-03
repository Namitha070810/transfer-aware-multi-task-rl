"""Collect everything the dashboard shows from reports/, results/ and docs/ into one JSON-able dict.

Every number in the dashboard comes from a CSV in reports/ or a run log in results/runs/.
"""
import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEDULERS = ["random", "uniform", "difficulty", "learning_progress", "transfer_aware"]
B4 = ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"]
A4 = ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"]


def p(*parts):
    return os.path.join(ROOT, *parts)


def csv(name):
    return pd.read_csv(p("reports", name))


def clean(x):
    """DataFrame / ndarray -> JSON-safe python (NaN -> None)."""
    if isinstance(x, pd.DataFrame):
        return json.loads(x.to_json(orient="records"))
    return json.loads(json.dumps(x, default=lambda o: None if math.isnan(float(o)) else float(o)))


def boot_ci(Y, n=400, seed=0):
    rng = np.random.default_rng(seed)
    boots = np.array([Y[rng.integers(0, len(Y), len(Y))].mean(0) for _ in range(n)])
    return np.quantile(boots, 0.025, axis=0), np.quantile(boots, 0.975, axis=0)


def curves(exp: str, tasks: list[str], scheds: list[str]) -> dict:
    out = {}
    for s in scheds:
        logs = [pd.read_csv(f) for f in sorted(glob.glob(p("results", "runs", exp, f"{s}_s*", "log.csv")))]
        if not logs:
            continue
        n = min(len(d) for d in logs)
        entry = {"step": logs[0].step[:n].tolist(), "n_seeds": len(logs)}
        for key in ["mean_success"] + [f"success_{t}" for t in tasks]:
            Y = np.array([d[key][:n] for d in logs])
            lo, hi = boot_ci(Y)
            entry[key] = {"mean": Y.mean(0).round(4).tolist(), "lo": lo.round(4).tolist(), "hi": hi.round(4).tolist()}
        out[s] = entry
    return out


def calibration() -> dict:
    out = {}
    for task_dir in sorted(glob.glob(p("results", "calibration", "*"))):
        task = os.path.basename(task_dir)
        if not task.startswith(("fetch_", "mw_")):
            continue
        for f in sorted(glob.glob(os.path.join(task_dir, "*_seed*.csv"))):
            impl, seed = os.path.basename(f)[:-4].split("_seed")
            d = pd.read_csv(f)
            out.setdefault(task, {}).setdefault(impl, []).append(
                {"seed": int(seed), "step": d.step.tolist(), "success": d.eval_success.round(4).tolist()})
    return out


def status_board() -> list[dict]:
    rows = []
    for line in open(p("docs", "README.md")):
        m = re.match(r"\| \[(M\d+)\]\(([^)]+)\) \| ([^|]+) \| ([^|]+) \| (.+) \|\s*$", line)
        if m:
            rows.append({"id": m.group(1), "doc": m.group(2), "name": m.group(3).strip(), "phase": m.group(4).strip(),
                         "status": m.group(5).replace("**", "").strip()})
    return rows


def decisions() -> list[dict]:
    rows = []
    for line in open(p("docs", "DECISIONS.md")):
        m = re.match(r"\| (D\d+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| (.*) \|\s*$", line)
        if m:
            rows.append({"id": m.group(1), "date": m.group(2).strip(), "decision": m.group(3).strip(),
                         "reason": m.group(4).strip()})
    return rows


def load() -> dict:
    final = csv("final_b4_runs.csv")
    abl = csv("ablation_b4_runs.csv")
    figs = sorted(os.path.basename(f) for f in glob.glob(p("reports", "figures", "*.png")))
    rm = csv("replay_mode_comparison.csv")
    return {
        "status": status_board(),
        "decisions": decisions(),
        "schedulers": SCHEDULERS, "b4": B4, "a4": A4,
        "final_runs": clean(final), "final_summary": clean(csv("final_b4_summary.csv")),
        "final_curves": curves("final_b4", B4, SCHEDULERS),
        "pairwise": clean(csv("final_b4_pairwise_tests.csv")),
        "step_alloc": clean(csv("final_b4_step_allocation.csv").rename(columns={"Unnamed: 0": "scheduler"})),
        "online_T_b4": clean(csv("final_b4_online_transfer_matrix.csv").rename(columns={"Unnamed: 0": "task"})),
        "ablation_runs": clean(abl), "ablation_cmp": clean(csv("ablation_b4_comparison.csv")),
        "ablation_vs_full": clean(csv("ablation_b4_vs_full.csv")),
        "replay": clean(rm), "pilot_runs": clean(csv("pilot_runs.csv")),
        "transfer_a4": clean(csv("transfer_matrix_summary.csv")), "transfer_b4": clean(csv("transfer_b4_matrix_summary.csv")),
        "g2": clean(csv("transfer_gate_g2.csv")), "asym": clean(csv("transfer_asymmetry.csv")),
        "quality": clean(csv("transfer_source_target_quality.csv")),
        "h3_a4": clean(csv("m7_online_vs_offline_spearman.csv")), "h3_b4": clean(csv("h3_b4_online_vs_offline.csv")),
        "calibration": calibration(), "calibration_table": clean(csv("calibration_summary.csv")),
        "figures": figs, "tests_per_file": clean(csv("m11_tests_per_file.csv")),
        "n_runs_final": int(len(final)), "n_runs_ablation": int(len(abl)),
    }


if __name__ == "__main__":
    d = load()
    print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in d.items()})
