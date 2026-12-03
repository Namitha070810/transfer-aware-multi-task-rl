"""Pairwise statistics for an experiment (default final_b4): Welch t-test, Mann-Whitney U, bootstrap 95% CI
of the mean difference and Cohen's d, for every scheduler pair and key metric.
PYTHONPATH=. python scripts/final_stats.py --experiment final_b4
Writes reports/<experiment>_pairwise_tests.csv and reports/<experiment>_hypotheses.csv.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy import stats

p = argparse.ArgumentParser()
p.add_argument("--experiment", default="final_b4")
a = p.parse_args()
r = pd.read_csv(f"reports/{a.experiment}_runs.csv")
metrics = ["final_success", "auc_success", "final_return", "forgetting", "steps_to_50pct", "worst_task_final_success"]
rng = np.random.default_rng(0)
rows = []
for m in metrics:
    for s1, s2 in itertools.combinations(sorted(r.scheduler.unique()), 2):
        x, y = r[r.scheduler == s1][m].dropna().to_numpy(), r[r.scheduler == s2][m].dropna().to_numpy()
        if len(x) < 2 or len(y) < 2:
            continue
        diff = x.mean() - y.mean()
        boots = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(5000)]
        pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        rows.append({"metric": m, "A": s1, "B": s2, "mean_A": x.mean(), "mean_B": y.mean(), "diff_A_minus_B": diff,
                     "ci_lo": np.quantile(boots, 0.025), "ci_hi": np.quantile(boots, 0.975),
                     "welch_p": stats.ttest_ind(x, y, equal_var=False).pvalue,
                     "mannwhitney_p": stats.mannwhitneyu(x, y, alternative="two-sided").pvalue,
                     "cohens_d": diff / pooled if pooled > 0 else np.nan, "n_A": len(x), "n_B": len(y)})
t = pd.DataFrame(rows)
t["significant_0.05_uncorrected"] = t.welch_p < 0.05
t.to_csv(f"reports/{a.experiment}_pairwise_tests.csv", index=False)
ta = t[(t.A == "transfer_aware") | (t.B == "transfer_aware")]
print(ta[ta.metric.isin(["final_success", "auc_success", "forgetting", "steps_to_50pct"])]
      [["metric", "A", "B", "diff_A_minus_B", "ci_lo", "ci_hi", "welch_p", "mannwhitney_p", "cohens_d"]].round(3).to_string(index=False))
print("pairs with Welch p < 0.05:", int(t["significant_0.05_uncorrected"].sum()), "of", len(t),
      "(uncorrected; 5 metrics x 10 pairs = multiple comparisons)")
