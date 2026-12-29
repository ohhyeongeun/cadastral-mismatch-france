"""After the result (not planned, exploratory): what does the frozen ranker use, and would another one-line rule do as well?

    uv run --locked python explore.py    # writes confirm/explore.json
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import confirm
from cadint.codec import load
from cadint.frozen import difference, inputs, label, load_model, per_commune, scores, to_json
from cadint.study import MAX_COVER

GROUPS = {"creation_year": ["created_year"], "origin_and_source": ["origin", "source"], "use_nature_light": ["nature", "use", "light"],
          "size_shape_height": ["area", "compact", "fill", "height"], "coverage_and_distance": ["cover_raw", "cover_offset", "cover_buffer", "reg_distance"],
          "parcel_and_neighbours": ["cross_m2", "parcel_m2", "parcel_built", "reg_100m", "obs_100m", "offset_m"]}
REPEATS = 5


def one(insee):
    z = load(confirm.HOME / "data" / "2023" / f"{insee}.npz.xz")
    u, d = inputs(z)
    return d.assign(insee=insee, y=label(z["obs"][u], z["reg"], load(confirm.HOME / "data" / "2026" / f"{insee}.npz.xz")["later"]))


def rules(d):
    """Candidates first, then: newest record, least covered with 2 m tolerance, durable and large, durable and newest."""
    area = np.minimum(d.area.to_numpy(float), 9e6) / 1e7
    year = d.created_year.fillna(0).to_numpy(float)
    durable = ((d.light == "Non") & (d.nature != "Serre")).to_numpy(float)
    first = 1e6 * (d.cover_offset < MAX_COVER).to_numpy(float)
    return {"newest_first": first + year + area, "least_covered_first": first + 1 - d.cover_buffer.to_numpy() + area / 1e3,
            "durable_then_larger": first + 1e4 * durable + area, "durable_then_newest": first + 1e4 * durable + year + area}


if __name__ == "__main__":
    codes = sorted(pd.read_csv(confirm.HOME / "sample.csv", dtype=str).insee)
    with ProcessPoolExecutor(confirm.WORKERS) as ex:
        d = pd.concat(ex.map(one, codes), ignore_index=True)
    y, unit = d.y.to_numpy(bool), d.insee.to_numpy()
    model = load_model(confirm.HOME / "model.pkl", json.loads((confirm.HOME / "model.json").read_text(encoding="utf-8"))["sha256"])
    base = scores(d, model)
    t = per_commune(base, y, unit)
    assert abs(difference(t, "offset")["value"] - json.loads((confirm.HOME / "results.json").read_text(encoding="utf-8"))["primary_model_minus_offset"]["value"]) < 1e-9
    out = {"note": "exploratory, chosen after the result", "model_minus_rule": {}, "rule_minus_offset_rule": {}, "ap_lost_when_shuffled_within_communes": {}}
    for k, v in rules(d).items():
        r = per_commune(base.assign(raw=v), y, unit)
        out["model_minus_rule"][k] = difference(r, "raw") | {"mean_ap_of_rule": float(r.raw.mean())}
        out["rule_minus_offset_rule"][k] = difference(r.assign(model=r.raw), "offset")
    # The same rules on the 24 old communes (the model was fitted there, so only rules are compared).
    old = pd.read_csv(confirm.HOME / "train.csv.gz", dtype={"insee": str}, keep_default_na=False, na_values=[""]).fillna({"light": "", "nature": ""})
    b0 = scores(old, model)
    out["old_communes_rule_minus_offset_rule"] = {k: difference(per_commune(b0.assign(model=v), old.y.to_numpy(bool), old.insee.to_numpy()), "offset") for k, v in rules(old).items()}
    rng = np.random.default_rng(0)
    for name, cols in GROUPS.items():
        lost = []
        for _ in range(REPEATS):
            o = np.lexsort((rng.random(len(d)), unit))  # rows are sorted by commune, so this shuffles inside each
            x = d.copy()
            x[cols] = d[cols].to_numpy()[o] if len({d[c].dtype for c in cols}) == 1 else pd.DataFrame({c: d[c].to_numpy()[o] for c in cols})
            lost.append(t.model.mean() - per_commune(base.assign(model=scores(x, model).model), y, unit).model.mean())
        out["ap_lost_when_shuffled_within_communes"][name] = float(np.mean(lost))
    to_json(confirm.HOME / "explore.json", out)
    print(json.dumps(out, indent=1))
