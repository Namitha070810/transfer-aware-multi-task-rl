"""M10 ablation analysis on suite B4 plus hypothesis H3 on B4.
PYTHONPATH=. python scripts/ablation_report.py
Reads reports/final_b4_runs.csv (full method and baselines) and reports/ablation_b4_runs.csv (variants, seeds 0-2),
writes reports/ablation_b4_comparison.csv, reports/ablation_b4_vs_full.csv and reports/h3_b4_online_vs_offline.csv.
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

from src.transfer.offline_matrix import compare_matrices

full = pd.read_csv("reports/final_b4_runs.csv")
abl = pd.read_csv("reports/ablation_b4_runs.csv")
SEEDS = sorted(abl.seed.unique())
metrics = ["final_success", "auc_success", "final_return", "forgetting", "steps_to_50pct", "worst_task_final_success"]
ref = full[full.scheduler == "transfer_aware"]
ref_s = ref[ref.seed.isin(SEEDS)]
rows = [("transfer_aware (full, same seeds)", ref_s), ("transfer_aware (full, all 5 seeds)", ref)]
rows += [(f"{b} (same seeds)", full[(full.scheduler == b) & full.seed.isin(SEEDS)])
         for b in ["learning_progress", "difficulty", "uniform", "random"]]
rows += [(v, abl[abl.scheduler == v]) for v in
         ["ta_no_transfer", "ta_benefit_only", "ta_penalty_only", "ta_no_difficulty", "ta_no_lp", "transfer_aware_static"]
         if v in set(abl.scheduler)]
table = pd.DataFrame([{"variant": n, "n_seeds": len(d), **{f"{m}_mean": d[m].mean() for m in metrics},
                       **{f"{m}_std": d[m].std(ddof=0) for m in metrics}} for n, d in rows])
table.to_csv("reports/ablation_b4_comparison.csv", index=False)

rng = np.random.default_rng(0)
out = []
for name, d in rows[6:]:
    for m in metrics:
        x, y = d.sort_values("seed")[m].to_numpy(), ref_s.sort_values("seed")[m].to_numpy()
        if len(x) < 2 or np.isnan(x).all() or np.isnan(y).all():
            continue
        boots = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(5000)]
        out.append({"variant": name, "metric": m, "variant_mean": np.nanmean(x), "full_mean": np.nanmean(y),
                    "diff_variant_minus_full": np.nanmean(x) - np.nanmean(y), "ci_lo": np.quantile(boots, 0.025),
                    "ci_hi": np.quantile(boots, 0.975), "welch_p": stats.ttest_ind(x, y, equal_var=False).pvalue,
                    "n_variant": len(x), "n_full": len(y)})
pd.DataFrame(out).to_csv("reports/ablation_b4_vs_full.csv", index=False)
print(table[["variant", "n_seeds", "final_success_mean", "final_success_std", "auc_success_mean", "forgetting_mean",
             "steps_to_50pct_mean"]].round(3).to_string(index=False))

# H3 on suite B4: online T_hat of every final_b4 run vs the offline matrix
off = np.load("results/transfer_b4/matrix.npy")
res = []
for f in sorted(glob.glob("results/runs/final_b4/*/log.csv")):
    d = pd.read_csv(f)
    T = np.array(json.loads(d["T_hat"].iloc[-1]))
    res.append({"run": f.split("/")[-2], **compare_matrices(T, off)})
pd.DataFrame(res).to_csv("reports/h3_b4_online_vs_offline.csv", index=False)
r = pd.DataFrame(res)
print(f"H3 on B4: mean Spearman rho {r.spearman_rho.mean():.3f} over {len(r)} runs "
      f"({(r.spearman_rho > 0).mean():.0%} positive); online-mean vs offline: ", end="")
Ts = [np.array(json.loads(pd.read_csv(f)['T_hat'].iloc[-1])) for f in sorted(glob.glob('results/runs/final_b4/*/log.csv'))]
print(compare_matrices(np.mean(Ts, 0), off))
