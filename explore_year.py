"""After the result (not planned, exploratory): does the ranker still help on candidates whose database record is old?

    uv run --locked python explore_year.py    # writes confirm/explore_year.json
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import confirm
from cadint.frozen import difference, load_model, per_commune, scores, to_json
from cadint.study import MAX_COVER
from explore import one, rules

BANDS = {"up_to_2009": (0, 2009), "2010_2014": (2010, 2014), "2015_2019": (2015, 2019), "2020_or_later": (2020, 9999)}
SPLIT = 2020

if __name__ == "__main__":
    codes = sorted(pd.read_csv(confirm.HOME / "sample.csv", dtype=str).insee)
    with ProcessPoolExecutor(confirm.WORKERS) as ex:
        d = pd.concat(ex.map(one, codes), ignore_index=True)
    d = d[d.cover_offset < MAX_COVER].reset_index(drop=True)  # candidates only
    model = load_model(confirm.HOME / "model.pkl", json.loads((confirm.HOME / "model.json").read_text(encoding="utf-8"))["sha256"])
    s = scores(d, model).assign(raw=rules(d)["durable_then_newest"])  # the "raw" column carries the one-line rule
    y, unit, year = d.y.to_numpy(bool), d.insee.to_numpy(), d.created_year.to_numpy(float)
    out = {"note": "exploratory, chosen after the result; candidates only", "candidates": len(d), "year_missing": int(np.isnan(year).sum()), "by_year": {}, "ranker_minus_rule": {}}
    for k, (a, b) in BANDS.items():
        m = (year >= a) & (year <= b)
        out["by_year"][k] = {"candidates": int(m.sum()), "registered_later": int(y[m].sum()), "share": float(y[m].mean())}
    top = np.concatenate([np.flatnonzero(unit == c)[np.argsort(-s.model.to_numpy()[unit == c], kind="stable")[:20]] for c in np.unique(unit)])
    out["share_recorded_2020_or_later"] = {"all_candidates": float((year >= SPLIT).mean()), "ranker_top_20": float((year[top] >= SPLIT).mean())}
    for k, m in {"before_2020": year < SPLIT, "2020_or_later": year >= SPLIT}.items():
        t = per_commune(s[m], y[m], unit[m])
        out["ranker_minus_rule"][k] = {"offset": difference(t, "offset"), "durable_then_newest": difference(t, "raw")}
    to_json(confirm.HOME / "explore_year.json", out)
    print(json.dumps(out, indent=1))
