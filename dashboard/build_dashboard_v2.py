"""Build dashboard v2 (no module or decision tabs, plain tab headings, figure headings instead of file names).
PYTHONPATH=. python dashboard/build_dashboard_v2.py [--open]
Writes dashboard/index_v2.html (uses dashboard/assets/plotly.min.js and dashboard/figures/, so the dashboard folder is self-contained). Version 1 is unchanged.
"""
import argparse
import json
import os
import re
import shutil
import webbrowser

from plotly.offline import get_plotlyjs

from dashboard.data_loader import ROOT, load

D = os.path.join(ROOT, "dashboard")

# figure file -> heading shown in the gallery (files not listed here are not shown)
FIGURE_TITLES = {
    "m0_simulator_speed": "Raw simulator speed by environment",
    "m1_observation_padding": "Observation sizes before and after padding",
    "m2_her_and_task_conditioning": "Hindsight relabelling effect and task-conditioning test",
    "m3_calibration_curves": "Single-task learning curves: custom agent vs Stable-Baselines3 (Fetch)",
    "m3_final_success": "Final success of each Fetch task trained alone",
    "m3_metaworld_calibration": "Single-task learning curves (Meta-World)",
    "m4_pilot_learning_curves": "Pilot learning curves of the schedulers (Fetch, current-task replay)",
    "m5_monitor_signals": "Signals used by the scheduler: success, learning progress, difficulty",
    "m6_step_allocation": "Pilot: share of training steps per task and scheduler",
    "m7_transfer_bars": "Directional transfer per task pair with 95% intervals (Fetch)",
    "transfer_matrix_heatmap": "Directional transfer heatmap (Fetch)",
    "m7_online_vs_offline": "Online versus offline transfer estimates",
    "m7_b4_offline_transfer": "Directional transfer between Meta-World tasks",
    "m8_transfer_aware_decisions": "Tasks chosen and scores of the transfer-aware scheduler",
    "m9_throughput_and_overhead": "Training speed and scheduler overhead",
    "m10_replay_mode_comparison": "Effect of the replay mode on success and forgetting",
    "m10_final_learning_curves": "Final comparison: learning curves of the five schedulers",
    "m10_final_metrics": "Final comparison: success, area under the curve and forgetting per run",
    "m10_final_per_task_and_allocation": "Final comparison: per-task success and share of steps",
    "m10_final_online_transfer": "Online transfer estimate between Meta-World tasks",
    "m10_ablation": "Ablations of the transfer-aware scheduler",
    "m12_architecture_chunk": "One training chunk",
    "m12_demo_contact_sheet": "Demo rollouts: start, middle and end of an episode",
}


def build(out_dir: str = D) -> str:
    data = load()
    for k in ("status", "decisions", "tests_per_file"):
        data.pop(k, None)
    have = {f[:-4] for f in data["figures"]}
    figs = []
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    for k, title in FIGURE_TITLES.items():
        if k in have:                      # copy under a descriptive name so no module numbers appear in URLs
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            shutil.copy(os.path.join(ROOT, "reports", "figures", f"{k}.png"), os.path.join(out_dir, "figures", f"{slug}.png"))
            figs.append({"file": f"{slug}.png", "title": title})
    data["figures"] = figs
    os.makedirs(os.path.join(out_dir, "assets"), exist_ok=True)
    plotly = os.path.join(out_dir, "assets", "plotly.min.js")
    if not os.path.exists(plotly):
        with open(plotly, "w") as f:
            f.write(get_plotlyjs())
    tpl = open(os.path.join(D, "template_v2.html")).read()
    html = tpl.replace("/*DATA*/", json.dumps(data, separators=(",", ":"), default=str))
    out = os.path.join(out_dir, "index_v2.html")
    open(out, "w").write(html)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    out = build()
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)")
    if a.open:
        webbrowser.open("file://" + out)


if __name__ == "__main__":
    main()
