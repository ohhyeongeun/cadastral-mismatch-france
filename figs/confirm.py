"""Figure of the confirmatory test. Regenerate: uv run --locked python figs/confirm.py"""
import json
import os
import pathlib
import sys

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # no build date in the files
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "cadint"
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style  # noqa: E402


def draw(home):
    use_style()
    r = json.loads((home / "results.json").read_text(encoding="utf-8"))
    t = pd.read_csv(home / "communes.csv")
    d = (t.model - t.offset).sort_values(ascending=False)
    few = t.positives.loc[d.index] < 5
    fig, (a, b) = figure_grid(1, 2, width=WIDE, ratio=0.42)
    x = range(len(d))
    for m, c, mark, name in ((~few, PALETTE["blue"], "o", "5 or more positives"), (few, BASELINE, "s", "1-4 positives")):
        a.plot([i for i, k in zip(x, m) if k], d[m], mark, color=c, ms=3, label=name)
    a.axhline(0, color="black", lw=0.7)
    a.set_xlabel("New communes, sorted")
    a.set_ylabel("AP, model minus offset rule")
    a.legend(loc="upper right")
    s, q = r["secondary"], r["robustness"]
    rows = [("Primary: offset rule", r["primary_model_minus_offset"]), ("Bootstrap by department", q["bootstrap_over_departments"]),
            ("No correction", q["against_raw"]), ("2 m buffer", q["against_buffer"]), ("Area only", q["against_area_only"]),
            ("Best of four, re-picked", q["against_best_of_four_repicked"]), ("Candidates only", s["among_offset_candidates_only"])]
    if "at_least_5_positives" in s:
        rows.append(("5 or more positives", s["at_least_5_positives"]))
    for k, (_, v) in enumerate(rows):
        c = PALETTE["blue"] if k == 0 else BASELINE
        b.plot([v["low"], v["high"]], [k, k], color=c, lw=1.2)
        b.plot([v["value"]], [k], "o", color=c, ms=4)
    b.axvline(0, color="black", lw=0.7)
    b.set_yticks(range(len(rows)), [n for n, _ in rows])
    b.invert_yaxis()
    b.set_xlabel("Mean AP difference (95% interval)")
    panel_labels([a, b])
    save(fig, str(HERE / "confirm"))


if __name__ == "__main__":
    draw(HERE.parent / "confirm")
