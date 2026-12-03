"""M12 deliverables: thesis draft, slides and demo are generated from the results, not typed by hand."""
import glob
import os
import subprocess
import sys

import pandas as pd
from pptx import Presentation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTHONPATH": ROOT, "PYTHONWARNINGS": "ignore", "MPLBACKEND": "Agg"}


def run(script, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], cwd=ROOT, env=ENV,
                          capture_output=True, text=True)


def test_thesis_builds_with_resolved_tables_and_key_numbers(tmp_path):
    r = run("build_thesis.py", "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    t = (tmp_path / "thesis.md").read_text()
    assert "{{" not in t and "}}" not in t
    for needle in ("0.542", "0.386", "-0.690", "not supported", "# References", "# Abstract", "# 7. Conclusion"):
        assert needle in t, needle
    # every figure referenced in the thesis exists
    import re
    for rel in re.findall(r"\]\(\.\./reports/figures/([^)]+)\)", t):
        assert os.path.exists(os.path.join(ROOT, "reports", "figures", rel)), rel
    assert len(t.split()) > 5000
    # the generated tables carry the same numbers as the CSV they come from
    final = pd.read_csv(os.path.join(ROOT, "reports", "final_b4_runs.csv"))
    ta = final[final.scheduler == "transfer_aware"].final_success.mean()
    assert f"{ta:.3f}" in t


def test_slides_build_and_fit_the_page(tmp_path):
    r = run("build_slides.py", "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    prs = Presentation(str(tmp_path / "slides.pptx"))
    assert len(prs.slides) >= 12
    for i, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            assert sh.left >= 0 and sh.top >= 0, (i, sh.shape_type)
            assert sh.left + sh.width <= prs.slide_width + 10 and sh.top + sh.height <= prs.slide_height + 10, i
    text = " ".join(sh.text_frame.text for s in prs.slides for sh in s.shapes if sh.has_text_frame)
    assert "0.542" in text and "not supported" in text
    assert (tmp_path / "slides.md").read_text().count("## ") == len(prs.slides)


def test_demo_gifs_and_log_are_consistent():
    log = pd.read_csv(os.path.join(ROOT, "reports", "demo_rollouts.csv"))
    gifs = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ROOT, "demo", "*.gif"))}
    assert set(log.task) == gifs and len(gifs) == 7
    assert (log.success_rate_over_episodes >= 0.5).all()
    assert (log.gif_kb > 50).all()
