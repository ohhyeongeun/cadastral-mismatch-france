"""Figures from results/. Regenerate: uv run --locked python figs/make.py"""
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
from orx_figstyle import BASELINE, PALETTE, TEXT, figure, figure_grid, panel_labels, save, use_style  # noqa: E402

COLOR = {"raw": BASELINE, "buffer": PALETTE["orange"], "offset": PALETTE["blue"]}
NAME = {"raw": "No correction", "buffer": "2 m buffer", "offset": "Offset-corrected"}
MARK = {"raw": "s", "buffer": "^", "offset": "o"}


def whisker(ax, r, y, color, marker="o"):
    ax.plot([r["low"], r["high"]], [y, y], color=color, lw=1.2, solid_capstyle="butt")
    ax.plot([r["value"]], [y], marker, color=color, ms=4)


def ranking(res, out):
    fig, ax = figure(width=TEXT, ratio=0.36)
    rows = [("area_only", "Area only", BASELINE), ("raw", NAME["raw"], BASELINE),
            ("buffer", NAME["buffer"], COLOR["buffer"]), ("offset", NAME["offset"], COLOR["offset"]), ("model", "Gradient boosting", PALETTE["purple"])]
    for k, (key, _, c) in enumerate(rows):
        whisker(ax, res["ranking"][key]["ap"], k, c)
    ax.axvline(res["ranking"]["base_rate"]["value"], color="black", lw=0.7, ls=":")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, None)
    ax.set_xlabel("Average precision for later registration (95% interval over communes)")
    save(fig, str(out / "ranking"))


def crossing(res, out):
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.42)
    for k, r in enumerate(COLOR):
        whisker(a, {q: 100 * v for q, v in res["h3"][f"false_crossing_{r}"].items()}, k, COLOR[r], MARK[r])
        m = res["h3"]["at_the_false_alarm_rate_of_the_buffer"]
        x = [int(i) + 0.12 * (k - 1) for i in m]
        v = [res["h3"]["detected_after_push"][i][r] if r == "buffer" else m[i][r]["detected"] for i in m]
        b.errorbar(x, [100 * i["value"] for i in v], [[100 * (i["value"] - i["low"]) for i in v], [100 * (i["high"] - i["value"]) for i in v]],
                   color=COLOR[r], marker=MARK[r], ms=4, lw=1.2, label=NAME[r])
    a.set_yticks(range(3), [NAME[r] for r in COLOR])
    a.set_ylim(2.5, -0.5)
    a.set_xlim(0, None)
    a.set_xlabel("False crossings (% of pairs)")
    b.set_xticks([int(i) for i in m])
    b.set_xlabel("True protrusion injected (m)")
    b.set_ylabel("Flagged at equal false alarms (%)")
    b.set_ylim(0, 105)
    b.legend(loc="lower right")
    panel_labels([a, b])
    save(fig, str(out / "crossing"))


def known(res, out):
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.42)
    ka = res["known_answer"]
    x = [int(i) for i in ka]
    for r in COLOR:
        a.plot(x, [ka[i]["candidates"][r] for i in ka], color=COLOR[r], marker=MARK[r], ms=4, label=NAME[r])
        b.plot(x, [100 * ka[i]["deleted_found"][r]["value"] for i in ka], color=COLOR[r], marker=MARK[r], ms=4, label=NAME[r])
    a.set_ylabel("Missing-registration candidates")
    b.set_ylabel("Deleted buildings flagged (%)")
    a.set_ylim(0, None)
    b.set_ylim(0, 105)
    for ax in (a, b):
        ax.set_xticks(x)
        ax.set_xlabel("Injected map shift (m)")
    a.legend(loc="upper left")
    panel_labels([a, b])
    save(fig, str(out / "known_answer"))


def draw(results, out):
    res = json.loads((results / "results.json").read_text(encoding="utf-8"))
    use_style()
    for f in (ranking, crossing, known):
        f(res, out)


if __name__ == "__main__":
    draw(HERE.parent / "results", HERE)
