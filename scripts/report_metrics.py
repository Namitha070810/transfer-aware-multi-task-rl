"""Collect finished runs of an experiment into CSVs and print the headline numbers.
PYTHONPATH=. python scripts/report_metrics.py --experiment main
Writes reports/<experiment>_runs.csv (one row per run), <experiment>_summary.csv (mean/std/IQM/95% CI
per scheduler and metric) and <experiment>_headline.csv (compact mean ± std table).
"""
import argparse
import glob
import os

import pandas as pd

from src.analysis.metrics import HEADLINE, aggregate

p = argparse.ArgumentParser()
p.add_argument("--experiment", required=True)
p.add_argument("--out", default="reports")
p.add_argument("--root", default="results/runs")
a = p.parse_args()

files = sorted(glob.glob(f"{a.root}/{a.experiment}/*/metrics.csv"))
if not files:
    raise SystemExit(f"no finished runs under {a.root}/{a.experiment}")
runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
os.makedirs(a.out, exist_ok=True)
runs.to_csv(f"{a.out}/{a.experiment}_runs.csv", index=False)

metric_cols = [c for c in runs.columns if c not in ("experiment", "scheduler", "seed")]
summ, head = [], {}
for sched, g in runs.groupby("scheduler"):
    t = aggregate(g.to_dict("records"), metric_cols)
    t.insert(0, "scheduler", sched)
    summ.append(t)
    head[sched] = {m: f"{g[m].mean():.3f} ± {g[m].std(ddof=0):.3f} (n={g[m].notna().sum()})" for m in HEADLINE}
pd.concat(summ).to_csv(f"{a.out}/{a.experiment}_summary.csv", index=False)
headline = pd.DataFrame(head).T
headline.to_csv(f"{a.out}/{a.experiment}_headline.csv")
print(headline.to_string())
print(f"\nwrote {a.out}/{a.experiment}_{{runs,summary,headline}}.csv")
