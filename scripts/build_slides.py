"""Build the project presentation (slides/slides.pptx) and its outline (slides/slides.md).
PYTHONPATH=. python scripts/build_slides.py
All numbers are read from reports/*.csv; figures are the PNGs in reports/figures/.
"""
import argparse
import os

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

FIG = "reports/figures"
W, H = Inches(13.333), Inches(7.5)
NAVY, GREY, RED, GREEN = RGBColor(0x1d, 0x23, 0x30), RGBColor(0x5b, 0x64, 0x75), RGBColor(0xd6, 0x45, 0x45), RGBColor(0x1f, 0x9d, 0x55)

runs = pd.read_csv("reports/final_b4_runs.csv")
fm = runs.groupby("scheduler").final_success.agg(["mean", "std"])
fs = {k: f"{fm.loc[k, 'mean']:.3f} ± {runs[runs.scheduler == k].final_success.std(ddof=0):.3f}" for k in fm.index}
abl = pd.read_csv("reports/ablation_b4_comparison.csv").set_index("variant")
rep = pd.read_csv("reports/replay_mode_comparison.csv").groupby("replay").final_success.mean()
g2 = pd.read_csv("reports/transfer_gate_g2.csv").iloc[0]
tests = int(pd.read_csv("reports/m11_tests_per_file.csv").tests.sum())

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
blank = prs.slide_layouts[6]
outline = []


def text(slide, x, y, w, h, lines, size=18, bold=False, color=NAVY, bullets=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " + line) if bullets else line
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
        p.space_after = Pt(8)
    return tb


def picture(slide, name, x, y, w, h):
    path = f"{FIG}/{name}.png"
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = int(iw * scale), int(ih * scale)
    slide.shapes.add_picture(path, x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def add(title, bullets=None, fig=None, notes="", layout="split", size=18):
    s = prs.slides.add_slide(blank)
    text(s, Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9), [title], size=28, bold=True)
    if bullets and fig and layout == "split":
        text(s, Inches(0.5), Inches(1.4), Inches(4.7), Inches(5.6), bullets, size=size, bullets=True)
        picture(s, fig, Inches(5.4), Inches(1.4), Inches(7.5), Inches(5.6))
    elif bullets and fig:                                    # figure on top, bullets below
        picture(s, fig, Inches(0.5), Inches(1.2), Inches(12.3), Inches(4.0))
        text(s, Inches(0.5), Inches(5.3), Inches(12.3), Inches(2.0), bullets, size=size - 2, bullets=True)
    elif fig:
        picture(s, fig, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.8))
    else:
        text(s, Inches(0.7), Inches(1.5), Inches(11.9), Inches(5.5), bullets, size=size + 2, bullets=True)
    s.notes_slide.notes_text_frame.text = notes
    outline.append((title, bullets or [], fig, notes))
    return s


# ---- title
s = prs.slides.add_slide(blank)
text(s, Inches(0.8), Inches(2.0), Inches(11.7), Inches(2.0),
     ["Transfer-Aware Adaptive Deep Reinforcement Learning", "for Multi-Task Robotic Control"], size=36, bold=True)
text(s, Inches(0.8), Inches(4.3), Inches(11.7), Inches(1.6),
     ["Geethika S (BL.SC.P2DSC25012) · Namitha K Ram (BL.SC.P2DSC25021)", "MTech Data Science, Amrita School of Artificial Intelligence, Bengaluru",
      "Guide: Dr. Bharath K.P"], size=18, color=GREY)
outline.append(("Title", [], None, ""))

add("Problem and objectives",
    ["A shared agent learning several robot tasks: tasks can help (positive transfer) or hurt (negative transfer) each other",
     "Which task to train next is a decision: difficulty, learning progress and similarity are used today",
     "Idea: add empirically measured directional transfer, T(i→j), to the schedule",
     "Objectives: shared SAC baseline · four baseline schedulers · transfer matrix · transfer-aware scheduler · evaluation"],
    notes="Frame the question as a hypothesis that could fail: does measured transfer add information beyond learning progress?")
add("Method: one training chunk", fig="m12_architecture_chunk", layout="full",
    notes="Every scheduler uses the same trainer, so differences come only from the scheduling rule. Evaluation covers all tasks after each chunk.")
add("Environments and agent",
    ["Fetch (sparse reward) and Meta-World (dense reward), MuJoCo on CPU",
     "One interface: padded observation + goals + task one-hot",
     "Soft Actor-Critic, task-conditioned, per-task Hindsight Experience Replay",
     "Working suites: Fetch A4 (reach, reach-tight, push, push-wide) and Meta-World B4 (drawer-close, door-open, reach, button-press)"],
    fig="m1_observation_padding", notes="MTBench needs an NVIDIA GPU and was out of scope on the M4 laptop.")
add("Calibration: the agent learns the tasks", fig="m3_calibration_curves", layout="stack",
    bullets=["Reach 100% in 5k steps; Reach-tight 90%; Push ≈ 70% (seeds 95% / 45%); Push-wide ≈ 73% (500k steps)",
             "Matches Stable-Baselines3 on Reach; SB3 (untuned) did not learn Push, so that cross-check is inconclusive"],
    notes="Gate G1 conditional pass.")
add("Directional transfer on Fetch is significant and asymmetric", fig="transfer_matrix_heatmap",
    bullets=[f"{int(g2.significant)} of {int(g2.cells)} pairs significant ({int(g2.significant_positive)} positive, {int(g2.significant_negative)} negative)",
             "Reach ↔ Reach-tight help each other (+0.16); starting from Push hurts Reach (−0.34) and Reach-tight (−0.69); Reach does not help Push",
             "Caveat: Push sources reached only 7–14% success; Push-target cells are at the floor"],
    notes="Gate G2 pass with caveats. A symmetric similarity measure would miss this asymmetry.")
add("On Meta-World, transfer is weak", fig="m7_b4_offline_transfer", layout="stack",
    bullets=["9 of 12 pairs negative (mean −0.106); only door-open → drawer-close significant (+0.10)",
             "The online estimate tracks the offline matrix on Fetch (ρ = 0.73) but not on Meta-World (ρ = 0.006)"])
add("Replay design matters more than the scheduler", fig="m10_replay_mode_comparison", layout="stack",
    bullets=[f"Mean success: current-task replay {rep['current']:.3f}, mixed {rep['mixed']:.3f}, weighted {rep['weighted']:.3f}; forgetting 0.207 → 0.011",
             "Spread between schedulers 0.304 → 0.006: the pilot's scheduler ranking was an artefact of interference and was withdrawn"],
    notes="This control prevented reporting a false positive.")
add("Final comparison: Meta-World, 5 schedulers × 5 seeds", fig="m10_final_learning_curves", layout="stack",
    bullets=[f"Final success: transfer-aware {fs['transfer_aware']}, learning-progress {fs['learning_progress']}, random {fs['random']}, uniform {fs['uniform']}, hard-first {fs['difficulty']}",
             "Transfer-aware leads in the mean but ties with learning-progress and random; none of 60 pairwise tests survives correction"])
add("Per-run results and statistics", fig="m10_final_metrics", layout="stack",
    bullets=["Transfer-aware − hard-first +0.098 (p = 0.017 uncorrected), − uniform +0.073 (p = 0.055), − learning-progress +0.008 (p = 0.88)",
             "Door-open and button-press are far below their single-task level; no scheduler reaches 80%; curves still rising at 400k steps"])
add("Ablations: learning progress drives the scheduler", fig="m10_ablation", layout="stack",
    bullets=[f"Full {abl.loc['transfer_aware (full, same seeds)', 'final_success_mean']:.3f} · no transfer term {abl.loc['ta_no_transfer', 'final_success_mean']:.3f} · no learning-progress term {abl.loc['ta_no_lp', 'final_success_mean']:.3f} · static matrix {abl.loc['transfer_aware_static', 'final_success_mean']:.3f}",
             "Removing the transfer term changes nothing; removing learning progress costs 0.18 (3 seeds, wide intervals)"])
s = add("Hypotheses and verdicts",
        ["H1 fewer steps to a success level: not supported", "H2 less interference: not supported (learning-progress forgets least)",
         "H3 online estimate tracks offline matrix: supported on Fetch only (ρ 0.73 vs 0.006)",
         "H4 transfer term explains the gain: not supported (learning progress is the active term)",
         "Conclusion: the hypothesis that measured directional transfer improves scheduling is not supported by these experiments"],
        notes="State this plainly; the contributions are the analysis, the control for replay interference and the reproducible pipeline.")
add("Limitations and future work",
    ["3–5 seeds with large variance; one 400k-step budget; runs not converged; 10 evaluation episodes per task",
     "Untuned scheduler constants; Push and pick-place never learned; weak transfer between Meta-World tasks",
     "Next: a task set with strong learnable cross-task effects, more seeds and longer training, tuned schedulers, better transfer estimators, MTBench on a GPU"])
add("Reproducibility and demo", fig="m12_demo_contact_sheet",
    bullets=[f"{tests} automated tests; `make repro` re-derives every number from the saved logs",
             "Interactive dashboard: dashboard/index.html", "Demo GIFs of the calibration agents: demo/*.gif"],
    notes="The demo shows single-task calibration agents; the final multi-task runs did not keep checkpoints.")

_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default="slides")
OUT = _ap.parse_args().out_dir
os.makedirs(OUT, exist_ok=True)
prs.save(f"{OUT}/slides.pptx")
with open(f"{OUT}/slides.md", "w") as f:
    f.write("# Slide outline (generated by scripts/build_slides.py)\n\n")
    for i, (t, b, fig, n) in enumerate(outline, 1):
        f.write(f"## {i}. {t}\n")
        f.writelines(f"- {line}\n" for line in b)
        if fig:
            f.write(f"- figure: `reports/figures/{fig}.png`\n")
        if n:
            f.write(f"- notes: {n}\n")
        f.write("\n")
print(f"wrote {OUT}/slides.pptx ({len(prs.slides)} slides, {os.path.getsize(f'{OUT}/slides.pptx') // 1024} KB) and {OUT}/slides.md")
