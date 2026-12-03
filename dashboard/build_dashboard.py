"""Build the self-contained results dashboard: dashboard/index.html (+ assets/plotly.min.js).
PYTHONPATH=. python dashboard/build_dashboard.py [--open]
Open dashboard/index.html in any browser; no server or internet needed (figures are read from ../reports/figures).
"""
import argparse
import json
import os
import webbrowser

from plotly.offline import get_plotlyjs

from dashboard.data_loader import ROOT, load

D = os.path.join(ROOT, "dashboard")


def build(out_dir: str = D) -> str:
    """Write index.html and assets/plotly.min.js into out_dir; returns the html path."""
    data = load()
    os.makedirs(os.path.join(out_dir, "assets"), exist_ok=True)
    with open(os.path.join(out_dir, "assets", "plotly.min.js"), "w") as f:
        f.write(get_plotlyjs())
    tpl = open(os.path.join(D, "template.html")).read()
    html = tpl.replace("/*DATA*/", json.dumps(data, separators=(",", ":"), default=str))
    out = os.path.join(out_dir, "index.html")
    open(out, "w").write(html)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    out = build()
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB) + assets/plotly.min.js")
    if a.open:
        webbrowser.open("file://" + out)


if __name__ == "__main__":
    main()
