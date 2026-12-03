import json
import re

from dashboard.build_dashboard import build
from dashboard.data_loader import load


def test_data_loader_contents_match_reports():
    d = load()
    assert len(d["final_runs"]) == 25 and len(d["ablation_runs"]) == 18
    assert set(d["final_curves"]) == {"random", "uniform", "difficulty", "learning_progress", "transfer_aware"}
    c = d["final_curves"]["transfer_aware"]
    assert len(c["step"]) == len(c["mean_success"]["mean"]) == len(c["mean_success"]["lo"])
    assert all(lo <= m <= hi + 1e-9 for lo, m, hi in zip(c["mean_success"]["lo"], c["mean_success"]["mean"], c["mean_success"]["hi"]))
    assert len(d["pairwise"]) == 60 and len(d["transfer_a4"]) == 12 and len(d["transfer_b4"]) == 12
    ids = [s["id"] for s in d["status"]]
    assert ids == [f"M{i}" for i in range(14)]
    assert d["decisions"][-1]["id"].startswith("D") and len(d["figures"]) >= 20


def test_build_writes_selfcontained_html(tmp_path):
    out = build(str(tmp_path))
    html = open(out).read()
    assert (tmp_path / "assets" / "plotly.min.js").stat().st_size > 1_000_000
    m = re.search(r"const D = (\{.*?\});\nconst COL", html, re.DOTALL)
    data = json.loads(m.group(1))                                   # the embedded data is valid JSON
    means = {}
    for r in data["final_runs"]:
        means.setdefault(r["scheduler"], []).append(r["final_success"])
    assert round(sum(means["transfer_aware"]) / 5, 3) == 0.542      # the number shown on the overview card
    for tab in ("overview", "calibration", "transfer", "replay", "final", "ablation", "hyp", "figures", "modules"):
        assert f'<section id="{tab}">' in html


def test_dashboard_v2_has_no_module_or_decision_references(tmp_path):
    import os
    import re

    from dashboard.build_dashboard_v2 import build as build_v2
    out = build_v2(str(tmp_path))
    html = open(out).read()
    assert not re.search(r"\bM\d{1,2}\b|[Mm]odule|[Dd]ecision|Geethika|MTech", html)
    assert "Modules" not in html and "tests_per_file" not in html
    m = re.search(r"const D = (\{.*?\});\nconst COL", html, re.DOTALL)
    data = json.loads(m.group(1))
    assert "status" not in data and "decisions" not in data
    assert len(data["figures"]) >= 20
    for f in data["figures"]:
        assert not re.search(r"m\d+_|module", f["file"] + f["title"], re.IGNORECASE)
        assert os.path.getsize(tmp_path / "figures" / f["file"]) > 5_000
    for tab in ("overview", "calibration", "transfer", "replay", "final", "ablation", "hyp", "figures"):
        assert f'<section id="{tab}">' in html
    assert '<section id="modules">' not in html
