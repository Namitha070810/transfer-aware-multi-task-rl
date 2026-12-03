"""Assemble the thesis draft from thesis/chapters/*.md.

PYTHONPATH=. python scripts/build_thesis.py [--docx]
Placeholders {{table:NAME}} in the chapters are replaced by tables generated from reports/*.csv, so the numbers in
the text of the tables are never typed by hand. Writes thesis/thesis.md (and thesis/thesis.docx with --docx, needs pandoc).
"""
import argparse
import glob
import os
import re
import shutil
import subprocess

import pandas as pd

R = "reports"


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def t_calibration_fetch():
    d = pd.read_csv(f"{R}/calibration_summary.csv")
    d = d[d.task.str.startswith("fetch_")]
    d = d[["task", "impl", "seeds", "steps_run", "steps_to_50%", "steps_to_90%", "final_success"]]
    return md(d.rename(columns={"steps_run": "budget (steps)", "final_success": "final success (mean ± std)"}))


def t_calibration_mw():
    d = pd.read_csv(f"{R}/calibration_summary.csv")
    d = d[d.task.str.startswith("mw_")][["task", "seeds", "steps_run", "steps_to_50%", "steps_to_90%", "final_success"]]
    return md(d.rename(columns={"steps_run": "budget (steps)", "final_success": "final success (mean ± std)"}))


def matrix(summary_csv, order, short):
    s = pd.read_csv(summary_csv)
    rows = []
    for a in order:
        row = {"source \\ target": short(a)}
        for b in order:
            r = s[(s.source == a) & (s.target == b)]
            row[short(b)] = "–" if a == b else f"{r.T_mean.iloc[0]:+.3f}" + ("*" if r.significant.iloc[0] else "")
        rows.append(row)
    return md(pd.DataFrame(rows))


def t_transfer_a4():
    return matrix(f"{R}/transfer_matrix_summary.csv", ["fetch_reach", "fetch_reach_tight", "fetch_push", "fetch_push_wide"],
                  lambda t: t.replace("fetch_", ""))


def t_transfer_b4():
    return matrix(f"{R}/transfer_b4_matrix_summary.csv", ["mw_drawer-close", "mw_door-open", "mw_reach", "mw_button-press-topdown"],
                  lambda t: t.replace("mw_", ""))


def t_transfer_a4_ci():
    s = pd.read_csv(f"{R}/transfer_matrix_summary.csv")
    s["pair"] = s.source.str.replace("fetch_", "") + " → " + s.target.str.replace("fetch_", "")
    s["95% CI"] = s.apply(lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1)
    return md(s[["pair", "n_seeds", "T_mean", "95% CI", "direction", "jumpstart_mean", "final_gain_mean"]].round(3))


def t_g2():
    g = pd.read_csv(f"{R}/transfer_gate_g2.csv").iloc[0]
    return md(pd.DataFrame({"statistic": g.index, "value": [round(v, 3) for v in g.values]}))


def t_quality():
    return md(pd.read_csv(f"{R}/transfer_source_target_quality.csv").round(3))


def t_replay():
    d = pd.read_csv(f"{R}/replay_mode_comparison.csv")
    order = ["random", "uniform", "difficulty", "learning_progress", "transfer_aware", "transfer_aware_static"]
    rows = []
    for s in order:
        row = {"scheduler": s}
        for m in ["current", "mixed", "weighted"]:
            r = d[(d.scheduler == s) & (d.replay == m)].iloc[0]
            row[f"{m}: success"] = round(r.final_success, 3)
            row[f"{m}: forgetting"] = round(r.forgetting, 3)
        rows.append(row)
    return md(pd.DataFrame(rows))


def t_final():
    r = pd.read_csv(f"{R}/final_b4_runs.csv")
    order = ["transfer_aware", "learning_progress", "random", "uniform", "difficulty"]
    rows = []
    for s in order:
        g = r[r.scheduler == s]
        rows.append({"scheduler": s, "final success": f"{g.final_success.mean():.3f} ± {g.final_success.std(ddof=0):.3f}",
                     "success AUC": f"{g.auc_success.mean():.3f}", "forgetting": f"{g.forgetting.mean():.3f}",
                     "steps to 50%": f"{int(g.steps_to_50pct.mean()):,}" if g.steps_to_50pct.notna().all() else
                     f"{int(g.steps_to_50pct.mean()):,} ({g.steps_to_50pct.notna().sum()}/5 runs)",
                     "worst-task success": f"{g.worst_task_final_success.mean():.3f}"})
    return md(pd.DataFrame(rows))


def t_final_per_task():
    r = pd.read_csv(f"{R}/final_b4_runs.csv")
    cols = [c for c in r.columns if c.startswith("final_success_mw_")]
    d = r.groupby("scheduler")[cols].mean().round(3)
    d.columns = [c.replace("final_success_mw_", "") for c in cols]
    return md(d.reindex(["transfer_aware", "learning_progress", "random", "uniform", "difficulty"]).reset_index())


def t_final_alloc():
    d = pd.read_csv(f"{R}/final_b4_step_allocation.csv")
    d = d.rename(columns={d.columns[0]: "scheduler"})
    num = d.columns[1:]
    d[num] = (d[num] * 100).round(0).astype(int).astype(str) + "%"
    return md(d)


def t_pairwise():
    t = pd.read_csv(f"{R}/final_b4_pairwise_tests.csv")
    t = t[(t.metric == "final_success") & ((t.A == "transfer_aware") | (t.B == "transfer_aware"))].copy()
    t["comparison"] = t.apply(lambda r: f"{r.A} − {r.B}" if r.A == "transfer_aware" else f"transfer_aware − {r.A}", axis=1)
    t["diff"] = t.apply(lambda r: r.diff_A_minus_B if r.A == "transfer_aware" else -r.diff_A_minus_B, axis=1)
    t["95% CI"] = t.apply(lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" if r.A == "transfer_aware" else f"[{-r.ci_hi:+.3f}, {-r.ci_lo:+.3f}]", axis=1)
    return md(t[["comparison", "diff", "95% CI", "welch_p", "mannwhitney_p"]].round(3))


def t_ablation():
    c = pd.read_csv(f"{R}/ablation_b4_comparison.csv")
    v = pd.read_csv(f"{R}/ablation_b4_vs_full.csv")
    v = v[v.metric == "final_success"].set_index("variant")
    rows = []
    for _, r in c.iterrows():
        row = {"variant": r.variant, "n": int(r.n_seeds), "final success": f"{r.final_success_mean:.3f} ± {r.final_success_std:.3f}",
               "AUC": f"{r.auc_success_mean:.3f}", "forgetting": f"{r.forgetting_mean:.3f}"}
        if r.variant in v.index:
            x = v.loc[r.variant]
            row["Δ vs full (95% CI; Welch p)"] = f"{x.diff_variant_minus_full:+.3f} [{x.ci_lo:+.3f}, {x.ci_hi:+.3f}]; p={x.welch_p:.2f}"
        else:
            row["Δ vs full (95% CI; Welch p)"] = "–"
        rows.append(row)
    return md(pd.DataFrame(rows))


def t_h3():
    a, b = pd.read_csv(f"{R}/m7_online_vs_offline_spearman.csv"), pd.read_csv(f"{R}/h3_b4_online_vs_offline.csv")
    a = a[a.scheduler != "transfer_aware_static"]
    return md(pd.DataFrame([{"suite": "Fetch A4 (pilot)", "runs": len(a), "mean Spearman ρ": round(a.spearman_rho.mean(), 3),
                             "share positive": f"{(a.spearman_rho > 0).mean():.0%}"},
                            {"suite": "Meta-World B4 (final)", "runs": len(b), "mean Spearman ρ": round(b.spearman_rho.mean(), 3),
                             "share positive": f"{(b.spearman_rho > 0).mean():.0%}"}]))


def t_tests():
    d = pd.read_csv(f"{R}/m11_tests_per_file.csv").sort_values("tests", ascending=False)
    return md(d)


def t_demo():
    d = pd.read_csv(f"{R}/demo_rollouts.csv")
    return md(d[["task", "success_rate_over_episodes", "episodes"]].rename(columns={"success_rate_over_episodes": "success rate"}))


TABLES = {k[2:]: v for k, v in globals().items() if k.startswith("t_") and callable(v)}


def values() -> dict:
    return {"tests_total": str(int(pd.read_csv(f"{R}/m11_tests_per_file.csv").tests.sum()))}


def fill(text: str) -> str:
    text = re.sub(r"\{\{value:([a-z0-9_]+)\}\}", lambda m: values()[m.group(1)], text)

    def rep(m):
        name = m.group(1)
        if name not in TABLES:
            raise KeyError(f"unknown table placeholder {name}")
        return TABLES[name]()
    return re.sub(r"\{\{table:([a-z0-9_]+)\}\}", rep, text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", action="store_true")
    ap.add_argument("--out-dir", default="thesis")
    a = ap.parse_args()
    parts = [fill(open(f).read()) for f in sorted(glob.glob("thesis/chapters/*.md"))]
    out = "\n\n".join(parts)
    assert "{{" not in out, "unresolved placeholder"
    os.makedirs(a.out_dir, exist_ok=True)
    open(f"{a.out_dir}/thesis.md", "w").write(out + "\n")
    print(f"wrote {a.out_dir}/thesis.md ({len(out.split()):,} words, {len(parts)} chapters)")
    if a.docx:
        pandoc = shutil.which("pandoc") or "/opt/anaconda3/bin/pandoc"
        subprocess.run([pandoc, f"{a.out_dir}/thesis.md", "-o", f"{a.out_dir}/thesis.docx", "--toc", "--resource-path=thesis:."], check=True)
        print(f"wrote {a.out_dir}/thesis.docx")


if __name__ == "__main__":
    main()
