"""Regenerate every report figure, one function per module.
PYTHONPATH=. python scripts/make_figures.py            # all modules whose data exists
PYTHONPATH=. python scripts/make_figures.py m3 m7      # selected modules
Images go to reports/figures/<module>_<name>.png; the numbers behind them are the CSVs in reports/.
"""
import glob
import itertools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = "reports/figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
PALETTE = {"random": "#9aa0a6", "uniform": "#1f77b4", "difficulty": "#ff7f0e", "learning_progress": "#2ca02c",
           "transfer_aware": "#d62728", "transfer_aware_static": "#9467bd"}
TASKS = ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"]
SHORT = {t: t.replace("fetch_", "") for t in TASKS}


def save(fig, name):
    path = f"{FIG}/{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def pilot_logs(exp="pilot") -> dict:
    out = {}
    for f in sorted(glob.glob(f"results/runs/{exp}/*/log.csv")):
        sched, _seed = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)
        out.setdefault(sched, []).append(pd.read_csv(f))
    return out


# ---------------------------------------------------------------- M0
def m0():
    d = pd.DataFrame({"env": ["FetchReach", "FetchPush", "FetchPickAndPlace", "FetchSlide", "MetaWorld reach"],
                      "steps_per_s": [2078, 1784, 1886, 1630, 7379]})   # M0 smoke test, random actions, 1 process
    d.to_csv("reports/m0_simulator_speed.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.barh(d.env, d.steps_per_s, color="#4c78a8")
    for i, v in enumerate(d.steps_per_s):
        ax.text(v, i, f" {v}", va="center")
    ax.set_xlabel("raw simulator steps / s (1 process, random actions)")
    ax.set_title("M0: simulator speed on Apple M4")
    save(fig, "m0_simulator_speed")


# ---------------------------------------------------------------- M1
def m1():
    from src.envs.registry import SUITES, suite_pad_dim
    from src.envs.registry import TASKS as REG
    names = SUITES["A4"] + SUITES["B"]
    d = pd.DataFrame({"task": names, "raw_obs_dim": [REG[t].obs_dim for t in names],
                      "suite": ["A4"] * 4 + ["B"] * 6})
    d["padded_dim"] = [suite_pad_dim(SUITES[s]) for s in d.suite]
    d["policy_input_dim"] = d.padded_dim + 3 + [len(SUITES[s]) for s in d.suite]
    d.to_csv("reports/m1_task_dimensions.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(d))
    ax.bar(x, d.padded_dim, color="#c9d4e3", label="zero-padded to suite max")
    ax.bar(x, d.raw_obs_dim, color="#4c78a8", label="raw observation")
    ax.set_xticks(x, [t.replace("fetch_", "").replace("mw_", "mw:") for t in d.task], rotation=35, ha="right")
    ax.set_ylabel("observation size"); ax.legend(); ax.set_title("M1: one interface for every task")
    save(fig, "m1_observation_padding")


# ---------------------------------------------------------------- M2
def m2():
    import torch

    from src.agents.replay import EpisodeBuffer
    from src.agents.sac import SACAgent, SACConfig
    from src.envs.registry import make_env
    # (a) HER: share of sparse rewards that are "success" before vs after relabelling (random FetchPush episodes)
    env = make_env("fetch_push", ["fetch_push"], seed=0)
    env.action_space.seed(0)      # random actions must be seeded or the figure changes on every run
    buf = EpisodeBuffer(200, 50, 25, 3, 4, 0.8, lambda ag, dg: env.compute_reward(ag, dg, {}))
    for ep in range(150):
        o, _ = env.reset(seed=ep)
        obs, ag, acts, rews = [o["observation"]], [o["achieved_goal"]], [], []
        for _ in range(50):
            a = env.action_space.sample()
            o, r, *_ = env.step(a)
            obs.append(o["observation"]); ag.append(o["achieved_goal"]); acts.append(a); rews.append(r)
        buf.add_episode(np.array(obs), np.array(ag), o["desired_goal"], np.array(acts), np.array(rews), np.zeros(50))
    s = buf.sample(20000, np.random.default_rng(0))
    orig = np.mean(np.concatenate([buf.rew[e, :50] for e in range(buf.size)]) == 0)
    after = np.mean(s["reward"] == 0)
    pd.DataFrame([{"share_success_reward_original": orig, "share_success_reward_after_her": after}]).to_csv(
        "reports/m2_her_effect.csv", index=False)
    # (b) toy two-task learning curve
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ag = SACAgent(SACConfig(obs_dim=6, n_tasks=2, hidden=64, lr=1e-3))
    def batch(n=128):
        task = rng.integers(0, 2, n); goal = rng.uniform(-.8, .8, (n, 3)).astype(np.float32)
        act = rng.uniform(-1, 1, (n, 4)).astype(np.float32)
        tgt = goal * np.where(task == 0, 1.0, -1.0)[:, None]
        return {"obs": np.zeros((n, 6), np.float32), "next_obs": np.zeros((n, 6), np.float32), "goal": goal, "action": act,
                "reward": (-((act[:, :3] - tgt) ** 2).sum(1)).astype(np.float32), "terminated": np.ones(n, np.float32), "task_idx": task}
    def err():
        g = np.random.default_rng(1).uniform(-.8, .8, (20, 3)); out = []
        for task, sign in [(0, 1.0), (1, -1.0)]:
            e = []
            for x in g:
                oh = np.zeros(2, np.float32); oh[task] = 1
                e.append(np.abs(ag.act({"observation": np.zeros(6, np.float32), "desired_goal": x.astype(np.float32), "task_onehot": oh}, True)[:3] - sign * x).mean())
            out.append(np.mean(e))
        return out
    pts = []
    for u in range(2501):
        if u % 125 == 0:
            pts.append((u, *err()))
        ag.update(batch())
    d = pd.DataFrame(pts, columns=["updates", "task0_abs_error", "task1_abs_error"])
    d.to_csv("reports/m2_toy_task_conditioning.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    axes[0].bar(["original", "after HER\nrelabel"], [orig, after], color=["#9aa0a6", "#2ca02c"])
    axes[0].set_ylabel("share of transitions with success reward"); axes[0].set_title("HER on random FetchPush")
    axes[1].plot(d.updates, d.task0_abs_error, label="task 0 (a = +g)"); axes[1].plot(d.updates, d.task1_abs_error, label="task 1 (a = −g)")
    axes[1].axhline(0.2, ls="--", c="k", lw=0.8); axes[1].set_xlabel("SAC updates"); axes[1].set_ylabel("mean |action − target|")
    axes[1].set_title("Task conditioning: same goals, opposite targets"); axes[1].legend()
    save(fig, "m2_her_and_task_conditioning")


# ---------------------------------------------------------------- M3
def m3():
    tasks = ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    for ax, t in zip(axes, tasks):
        for impl, c in [("custom", "#1f77b4"), ("sb3", "#ff7f0e")]:
            runs = [pd.read_csv(f) for f in sorted(glob.glob(f"results/calibration/{t}/{impl}_seed*.csv"))]
            for i, d in enumerate(runs):
                ax.plot(d.step / 1000, d.eval_success, c=c, alpha=0.35, lw=1)
            if runs:
                n = min(len(d) for d in runs)
                ax.plot(runs[0].step[:n] / 1000, np.mean([d.eval_success[:n] for d in runs], 0), c=c, lw=2, label=f"{impl} (n={len(runs)})")
        ax.set_title(SHORT[t]); ax.set_xlabel("env steps (k)"); ax.set_ylim(-0.02, 1.02); ax.legend(fontsize=7)
    axes[0].set_ylabel("eval success")
    fig.suptitle("M3: single-task calibration, custom SAC+HER vs Stable-Baselines3 (thin = seeds, thick = mean)", y=1.02)
    save(fig, "m3_calibration_curves")
    mw = ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown", "mw_push", "mw_pick-place"]
    if os.path.exists(f"results/calibration/{mw[0]}/custom_seed0.csv"):
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for t, c in zip(mw, ["#2ca02c", "#17becf", "#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"]):
            runs = [pd.read_csv(f) for f in sorted(glob.glob(f"results/calibration/{t}/custom_seed*.csv"))]
            for d in runs:
                ax.plot(d.step / 1000, d.eval_success, c=c, alpha=0.25, lw=1)
            n = min(len(d) for d in runs)
            ax.plot(runs[0].step[:n] / 1000, np.mean([d.eval_success[:n] for d in runs], 0), c=c, lw=2,
                    label=t.replace("mw_", ""))
        ax.set_xlabel("env steps (k)"); ax.set_ylabel("eval success (10 episodes)"); ax.legend(fontsize=7, ncol=2)
        ax.set_title("M3: Meta-World single-task calibration (SAC, dense reward, 2 seeds)")
        save(fig, "m3_metaworld_calibration")
    s = pd.read_csv("reports/calibration_summary.csv")
    s = s[(s.impl == "custom") & s.task.str.startswith("fetch_")]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar([SHORT[t] for t in s.task], [float(v.split("±")[0]) for v in s.final_success], color="#4c78a8")
    ax.set_ylabel("final eval success (custom)"); ax.set_title("M3: final success at calibration budget")
    save(fig, "m3_final_success")


# ---------------------------------------------------------------- M4 / M9 (training curves)
def m4():
    logs = pilot_logs()
    if not logs:
        return
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.1), sharex=True)
    for ax, key in zip(axes, ["mean_success"] + [f"success_{t}" for t in TASKS]):
        for sched, runs in logs.items():
            n = min(len(d) for d in runs)
            y = np.mean([d[key][:n] for d in runs], 0)
            ax.plot(runs[0].step[:n] / 1000, y, c=PALETTE[sched], label=sched, lw=1.6)
        ax.set_title(key.replace("success_fetch_", "").replace("_", " "), fontsize=9); ax.set_xlabel("env steps (k)")
    axes[0].set_ylabel("eval success"); axes[0].legend(fontsize=6)
    fig.suptitle("M4 pilot: shared agent, mean over seeds (2) per scheduler", y=1.02)
    save(fig, "m4_pilot_learning_curves")


# ---------------------------------------------------------------- M5
def m5():
    from src.monitoring.monitor import TaskMonitor
    logs = pilot_logs()
    if "transfer_aware" not in logs:
        return
    d = logs["transfer_aware"][0]
    m = TaskMonitor(TASKS, prior={"fetch_reach": 0, "fetch_reach_tight": .1, "fetch_push": .31, "fetch_push_wide": .27})
    rows = []
    for _, r in d.iterrows():
        m.record(np.array([r[f"success_{t}"] for t in TASKS]), np.zeros(4), chosen=int(r["chosen"]), steps=0)
        s = m.snapshot()
        for i, t in enumerate(TASKS):
            rows.append({"step": r["step"], "task": t, "success": s["success"][i], "lp": s["lp"][i], "difficulty": s["difficulty"][i]})
    z = pd.DataFrame(rows); z.to_csv("reports/m5_monitor_signals_example.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, col in zip(axes, ["success", "lp", "difficulty"]):
        for t in TASKS:
            g = z[z.task == t]; ax.plot(g.step / 1000, g[col], label=SHORT[t])
        ax.set_title(col); ax.set_xlabel("env steps (k)")
    axes[0].legend(fontsize=7)
    fig.suptitle("M5: monitor signals for one transfer-aware pilot run", y=1.03)
    save(fig, "m5_monitor_signals")


# ---------------------------------------------------------------- M6 / M8 (what the schedulers did)
def m6():
    logs = pilot_logs()
    if not logs:
        return
    rows = []
    for sched, runs in logs.items():
        for d in runs:
            alloc = np.array(json.loads(d["steps_on_task"].iloc[-1]), float)
            rows.append({"scheduler": sched, **{t: a / alloc.sum() for t, a in zip(TASKS, alloc)}})
    z = pd.DataFrame(rows).groupby("scheduler").mean().reindex(list(PALETTE))
    z.to_csv("reports/m6_step_allocation.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    left = np.zeros(len(z))
    for t, c in zip(TASKS, ["#9ecae1", "#4292c6", "#fd8d3c", "#d94801"]):
        ax.barh(z.index, z[t], left=left, color=c, label=SHORT[t]); left += z[t].to_numpy()
    ax.set_xlabel("share of training steps"); ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save(fig, "m6_step_allocation")


def m8():
    logs = pilot_logs()
    if "transfer_aware" not in logs:
        return
    d = logs["transfer_aware"][0]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    chosen = d[d.chosen >= 0]
    axes[0].scatter(chosen.step / 1000, chosen.chosen, c=[["#9ecae1", "#4292c6", "#fd8d3c", "#d94801"][int(c)] for c in chosen.chosen], s=14)
    axes[0].set_yticks(range(4), [SHORT[t] for t in TASKS]); axes[0].set_title("task chosen at each chunk (transfer-aware, pilot seed 100)")
    for t in TASKS:
        axes[1].plot(d.step / 1000, d[f"score_{t}"], label=SHORT[t])
    axes[1].set_ylabel("score"); axes[1].set_xlabel("env steps (k)"); axes[1].legend(fontsize=7, ncol=4)
    axes[1].set_title("scheduler scores (nan during the round-robin warm-up)")
    save(fig, "m8_transfer_aware_decisions")


# ---------------------------------------------------------------- M7
def m7():
    s = pd.read_csv("reports/transfer_matrix_summary.csv")
    s["pair"] = s.source.str.replace("fetch_", "") + " → " + s.target.str.replace("fetch_", "")
    s = s.sort_values("T_mean")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    cols = ["#d62728" if d == "negative" else "#2ca02c" if d == "positive" else "#9aa0a6" for d in s.direction]
    ax.barh(s.pair, s.T_mean, xerr=[s.T_mean - s.ci_lo, s.ci_hi - s.T_mean], color=cols, capsize=2)
    ax.axvline(0, c="k", lw=0.8); ax.set_xlabel("T(i→j): success-AUC gain vs scratch (95% CI, 3 seeds)")
    ax.set_title("M7: directional transfer (green/red = significant)")
    save(fig, "m7_transfer_bars")
    # heatmap of the full matrix with significance stars
    M = np.load("results/transfer/matrix.npy")
    full = pd.read_csv("reports/transfer_matrix_summary.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(M, cmap="RdBu", vmin=-0.8, vmax=0.8)
    ax.set_xticks(range(4), [SHORT[t] for t in TASKS], rotation=30, ha="right")
    ax.set_yticks(range(4), [SHORT[t] for t in TASKS])
    ax.set_xlabel("target (fine-tuned)"); ax.set_ylabel("source (pre-trained)"); ax.grid(False)
    for a in range(4):
        for b in range(4):
            row = full[(full.source == TASKS[a]) & (full.target == TASKS[b])]
            ax.text(b, a, "–" if a == b else f"{M[a, b]:+.2f}" + ("*" if row.significant.iloc[0] else ""),
                    ha="center", va="center", fontsize=9)
    ax.set_title("Directional transfer T(i→j)\n* = 95% CI excludes 0", fontsize=10)
    fig.colorbar(im, fraction=0.046)
    save(fig, "transfer_matrix_heatmap")
    # online (pilot) vs offline
    logs = pilot_logs()
    if "transfer_aware" in logs:
        off = np.load("results/transfer/matrix.npy"); mask = ~np.eye(4, dtype=bool)
        fig, ax = plt.subplots(figsize=(4.3, 4))
        rows = []
        for sched, runs in logs.items():
            for d in runs:
                T = np.array(json.loads(d["T_hat"].iloc[-1]))
                from src.transfer.offline_matrix import compare_matrices
                c = compare_matrices(T, off); rows.append({"scheduler": sched, **c})
                ax.scatter(off[mask], T[mask], s=12, alpha=0.5, c=PALETTE[sched])
        pd.DataFrame(rows).to_csv("reports/m7_online_vs_offline_spearman.csv", index=False)
        ax.set_xlabel("offline T (fine-tuning)"); ax.set_ylabel("online T̂ (final, per run)")
        ax.set_title("H3: online vs offline transfer"); save(fig, "m7_online_vs_offline")


# ---------------------------------------------------------------- M9
def m9():
    logs = pilot_logs()
    if not logs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for sched, runs in logs.items():
        axes[0].bar(sched, np.mean([d["sps"][d["sps"] > 0].mean() for d in runs]), color=PALETTE[sched])
    axes[0].set_ylabel("training steps / s per run"); axes[0].tick_params(axis="x", rotation=40)
    axes[0].set_title("throughput (12 runs in parallel)")
    for sched, runs in logs.items():
        axes[1].bar(sched, np.mean([100 * d["sched_s"].sum() / d["wall_s"].iloc[-1] for d in runs]), color=PALETTE[sched])
    axes[1].set_ylabel("scheduler time (% of wall-clock)"); axes[1].tick_params(axis="x", rotation=40)
    axes[1].set_title("scheduler overhead")
    save(fig, "m9_throughput_and_overhead")


# ---------------------------------------------------------------- M10 step 1 (replay-mode check)
def m10():
    runs = {"current": "reports/pilot_runs.csv", "mixed": "reports/replay_mixed_runs.csv",
            "weighted": "reports/replay_weighted_runs.csv"}
    r = pd.concat([pd.read_csv(f).assign(replay=m) for m, f in runs.items() if os.path.exists(f)])
    order = list(PALETTE)
    share = [c for c in r.columns if c.startswith("step_share_")]
    cols = ["final_success", "auc_success", "final_return", "forgetting", "final_success_fetch_reach",
            "final_success_fetch_reach_tight", "final_success_fetch_push", "final_success_fetch_push_wide", *share]
    r.groupby(["scheduler", "replay"])[cols].mean().round(3).to_csv("reports/replay_mode_comparison.csv")
    modes = [(m, c) for m, c in [("current", "#9aa0a6"), ("mixed", "#2ca02c"), ("weighted", "#1f77b4")]
             if m in set(r.replay)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    x, w = np.arange(len(order)), 0.8 / len(modes)
    for ax, key, title in zip(axes, ["final_success", "forgetting", "final_success_fetch_push"],
                              ["mean final success (4 tasks)", "forgetting (peak - final)", "Push final success"]):
        for i, (mode, c) in enumerate(modes):
            g = r[r.replay == mode].groupby("scheduler")[key]
            m = g.mean().reindex(order)
            ax.bar(x + (i - (len(modes) - 1) / 2) * w, m, w, color=c, label=mode,
                   yerr=[m - g.min().reindex(order), g.max().reindex(order) - m], capsize=2)
        ax.set_xticks(x, order, rotation=40, ha="right", fontsize=7); ax.set_title(title); ax.legend(fontsize=7)
    fig.suptitle("M10 step 1: replay mode (300k steps, 2 seeds, whiskers = min/max)", y=1.03)
    save(fig, "m10_replay_mode_comparison")


# ---------------------------------------------------------------- M10 final run (Meta-World suite B4)
B4 = ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"]
B4S = {t: t.replace("mw_", "") for t in B4}


def m10_final():
    exp = "final_b4"
    logs = pilot_logs(exp)
    runs = pd.read_csv(f"reports/{exp}_runs.csv")
    order = ["random", "uniform", "difficulty", "learning_progress", "transfer_aware"]
    # 1. learning curves with 95% bootstrap bands over seeds
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.2), sharex=True)
    rng = np.random.default_rng(0)
    for ax, key in zip(axes, ["mean_success"] + [f"success_{t}" for t in B4]):
        for sched in order:
            n = min(len(d) for d in logs[sched])
            Y = np.array([d[key][:n] for d in logs[sched]])
            m = Y.mean(0)
            boots = np.array([Y[rng.integers(0, len(Y), len(Y))].mean(0) for _ in range(500)])
            lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
            x = logs[sched][0].step[:n] / 1000
            ax.plot(x, m, c=PALETTE[sched], label=sched, lw=1.6); ax.fill_between(x, lo, hi, color=PALETTE[sched], alpha=0.12)
        ax.set_title(key.replace("success_mw_", "").replace("_", " "), fontsize=9); ax.set_xlabel("env steps (k)")
    axes[0].set_ylabel("eval success"); axes[0].legend(fontsize=6)
    fig.suptitle("M10 final (Meta-World B4, 5 seeds, 400k steps): mean ± 95% bootstrap CI", y=1.03)
    save(fig, "m10_final_learning_curves")
    # 2. final success / AUC / forgetting with seeds
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, key, title in zip(axes, ["final_success", "auc_success", "forgetting"],
                              ["final success (mean of 4 tasks)", "success AUC", "forgetting (peak - final)"]):
        for i, sc in enumerate(order):
            v = runs[runs.scheduler == sc][key].to_numpy()
            boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            ax.bar(i, v.mean(), color=PALETTE[sc], alpha=0.7, yerr=[[v.mean() - lo], [hi - v.mean()]], capsize=3)
            ax.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)), v, c="k", s=9, zorder=3)
        ax.set_xticks(range(5), order, rotation=35, ha="right", fontsize=7); ax.set_title(title)
    fig.suptitle("M10 final: per-seed values (dots) and mean with 95% bootstrap CI", y=1.03)
    save(fig, "m10_final_metrics")
    # 3. per-task final success + step allocation
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    w = 0.16
    for i, sc in enumerate(order):
        g = runs[runs.scheduler == sc]
        axes[0].bar(np.arange(4) + (i - 2) * w, [g[f"final_success_{t}"].mean() for t in B4], w, color=PALETTE[sc], label=sc,
                    yerr=[g[f"final_success_{t}"].std(ddof=0) for t in B4], capsize=1.5)
    axes[0].set_xticks(range(4), [B4S[t] for t in B4]); axes[0].set_ylabel("final success"); axes[0].legend(fontsize=6)
    axes[0].set_title("final success per task (± std over seeds)")
    sh = runs.groupby("scheduler")[[f"step_share_{t}" for t in B4]].mean().reindex(order)
    sh.columns = [B4S[t] for t in B4]; sh.to_csv("reports/final_b4_step_allocation.csv")
    left = np.zeros(5)
    for t, c in zip(B4, ["#9ecae1", "#4292c6", "#fd8d3c", "#d94801"]):
        axes[1].barh(order, sh[B4S[t]], left=left, color=c, label=B4S[t]); left += sh[B4S[t]].to_numpy()
    axes[1].set_xlabel("share of training steps"); axes[1].legend(ncol=4, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    save(fig, "m10_final_per_task_and_allocation")
    # 4. mean online transfer estimate over all runs
    Ts = [np.array(json.loads(d["T_hat"].iloc[-1])) for runs_ in logs.values() for d in runs_]
    M = np.mean(Ts, 0)
    pd.DataFrame(M, index=[B4S[t] for t in B4], columns=[B4S[t] for t in B4]).to_csv("reports/final_b4_online_transfer_matrix.csv")
    fig, ax = plt.subplots(figsize=(5, 4.2)); lim = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim); ax.grid(False)
    ax.set_xticks(range(4), [B4S[t] for t in B4], rotation=30, ha="right"); ax.set_yticks(range(4), [B4S[t] for t in B4])
    for a_ in range(4):
        for b_ in range(4):
            ax.text(b_, a_, "-" if a_ == b_ else f"{M[a_, b_]:+.3f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("task whose success changed"); ax.set_ylabel("task trained for the chunk")
    ax.set_title("Online transfer estimate T̂ (mean over 25 runs)", fontsize=9); fig.colorbar(im, fraction=0.046)
    save(fig, "m10_final_online_transfer")


def m10_ablation():
    abl = pd.read_csv("reports/ablation_b4_runs.csv")
    full = pd.read_csv("reports/final_b4_runs.csv")
    seeds = sorted(abl.seed.unique())
    groups = [("full\nTA", full[(full.scheduler == "transfer_aware") & full.seed.isin(seeds)]),
              ("LP", full[(full.scheduler == "learning_progress") & full.seed.isin(seeds)])]
    names = {"ta_no_transfer": "no\ntransfer", "ta_benefit_only": "benefit\nonly", "ta_penalty_only": "penalty\nonly",
             "ta_no_difficulty": "no\ndifficulty", "ta_no_lp": "no\nLP", "transfer_aware_static": "static\nmatrix"}
    groups += [(n, abl[abl.scheduler == k]) for k, n in names.items() if k in set(abl.scheduler)]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, key, title in zip(axes, ["final_success", "auc_success", "forgetting"],
                              ["final success", "success AUC", "forgetting"]):
        for i, (n, d) in enumerate(groups):
            v = d[key].to_numpy()
            ax.bar(i, v.mean(), color="#d62728" if i == 0 else "#9aa0a6" if i == 1 else "#4c78a8", alpha=0.75)
            ax.scatter(np.full(len(v), i) + rng.uniform(-0.1, 0.1, len(v)), v, c="k", s=9, zorder=3)
        ax.set_xticks(range(len(groups)), [n for n, _ in groups], fontsize=7); ax.set_title(title)
    fig.suptitle(f"M10 ablations on Meta-World B4 (seeds {seeds}, 400k steps; dots = seeds)", y=1.03)
    save(fig, "m10_ablation")


def m7_b4():
    s = pd.read_csv("reports/transfer_b4_matrix_summary.csv")
    M = np.load("results/transfer_b4/matrix.npy")
    names = [B4S[t] for t in B4]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    im = axes[0].imshow(M, cmap="RdBu", vmin=-0.4, vmax=0.4); axes[0].grid(False)
    axes[0].set_xticks(range(4), names, rotation=30, ha="right"); axes[0].set_yticks(range(4), names)
    for a_ in range(4):
        for b_ in range(4):
            row = s[(s.source == B4[a_]) & (s.target == B4[b_])]
            axes[0].text(b_, a_, "-" if a_ == b_ else f"{M[a_, b_]:+.2f}" + ("*" if row.significant.iloc[0] else ""),
                         ha="center", va="center", fontsize=9)
    axes[0].set_xlabel("target (fine-tuned)"); axes[0].set_ylabel("source (pre-trained)")
    axes[0].set_title("Offline transfer T(i→j), Meta-World B4 (* = 95% CI excludes 0)", fontsize=9); fig.colorbar(im, ax=axes[0], fraction=0.046)
    s = s.assign(pair=s.source.str.replace("mw_", "") + " → " + s.target.str.replace("mw_", "")).sort_values("T_mean")
    cols = ["#d62728" if d == "negative" else "#2ca02c" if d == "positive" else "#9aa0a6" for d in s.direction]
    axes[1].barh(s.pair, s.T_mean, xerr=[s.T_mean - s.ci_lo, s.ci_hi - s.T_mean], color=cols, capsize=2)
    axes[1].axvline(0, c="k", lw=0.8); axes[1].set_xlabel("T (95% CI, 3 seeds)"); axes[1].tick_params(axis="y", labelsize=7)
    save(fig, "m7_b4_offline_transfer")


def m11():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests", "-p", "no:cacheprovider"],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."}).stdout
    counts = {}
    for line in out.splitlines():
        if "::" in line:
            f = line.split("::")[0].replace("tests/", "").replace(".py", "")
            counts[f] = counts.get(f, 0) + 1
    d = pd.DataFrame(sorted(counts.items(), key=lambda kv: kv[1]), columns=["test_file", "tests"])
    d.to_csv("reports/m11_tests_per_file.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(d.test_file, d.tests, color="#4c78a8")
    for i, v in enumerate(d.tests):
        ax.text(v, i, f" {v}", va="center", fontsize=8)
    ax.set_xlabel("collected tests (parametrised cases counted)")
    ax.set_title(f"M11: {int(d.tests.sum())} tests across {len(d)} files")
    save(fig, "m11_tests_per_file")


def m12():
    """Architecture / training-chunk diagram used in the thesis and slides."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_xlim(-0.1, 11.3); ax.set_ylim(-0.3, 3.6); ax.axis("off")
    w, gap = 1.85, 0.4
    spec = [("Scheduler\nrandom / uniform /\nhard-first / learning-\nprogress / transfer-aware", "#d62728"),
            ("Train one chunk on task k\n10k steps, shared SAC,\nper-task HER replay", "#1f77b4"),
            ("Evaluate ALL tasks\ndeterministic policy,\nfixed evaluation seeds", "#2ca02c"),
            ("Monitor\nsuccess, learning progress,\ndifficulty, need", "#ff7f0e"),
            ("Transfer estimate\nonline: change in success\noffline: pre-train/fine-tune", "#9467bd")]
    xs = [0.15 + i * (w + gap) for i in range(len(spec))]
    for x, (t, c) in zip(xs, spec):
        ax.add_patch(FancyBboxPatch((x, 1.3), w, 1.5, boxstyle="round,pad=0.04", fc=c, ec="none", alpha=0.18))
        ax.add_patch(FancyBboxPatch((x, 1.3), w, 1.5, boxstyle="round,pad=0.04", fc="none", ec=c, lw=1.6))
        ax.text(x + w / 2, 2.05, t, ha="center", va="center", fontsize=7.5)
    for x0, x1 in itertools.pairwise(xs):
        ax.add_patch(FancyArrowPatch((x0 + w + 0.05, 2.05), (x1 - 0.05, 2.05), arrowstyle="-|>", mutation_scale=12, color="k"))
    ax.add_patch(FancyArrowPatch((xs[-1] + w / 2, 1.25), (xs[0] + w / 2, 1.25), connectionstyle="arc3,rad=-0.22",
                                 arrowstyle="-|>", mutation_scale=12, color="k", lw=1.2))
    ax.text(5.5, -0.15, "scores and the transfer matrix feed the next choice of task", ha="center", fontsize=8, style="italic")
    ax.text(5.5, 3.3, "One training chunk (repeated until the step budget is used)", ha="center", fontsize=10, weight="bold")
    save(fig, "m12_architecture_chunk")


def m12_demo():
    """Contact sheet of the demo rollouts (first, middle and last frame of each GIF)."""
    import imageio.v2 as imageio
    tasks = ["fetch_reach", "fetch_push", "mw_drawer-close", "mw_door-open"]
    rows = []
    for t in tasks:
        path = f"demo/{t}.gif"
        if not os.path.exists(path):
            return
        fr = imageio.mimread(path, memtest=False)
        rows.append(np.concatenate([fr[0][:, :, :3], fr[len(fr) // 2][:, :, :3], fr[-1][:, :, :3]], axis=1))
    fig, ax = plt.subplots(figsize=(9, 9 * sum(r.shape[0] for r in rows) / rows[0].shape[1]))
    ax.imshow(np.concatenate(rows, axis=0)); ax.axis("off")
    save(fig, "m12_demo_contact_sheet")


ALL = {"m0": m0, "m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m7": m7, "m8": m8, "m9": m9, "m10": m10, "m10_final": m10_final, "m10_ablation": m10_ablation, "m7_b4": m7_b4, "m11": m11, "m12": m12, "m12_demo": m12_demo}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)):
        ALL[k]()
