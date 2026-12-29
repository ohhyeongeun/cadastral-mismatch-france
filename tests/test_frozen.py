import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import confirm
from cadint import frozen

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def train():
    d = pd.read_csv(ROOT / "confirm" / "train.csv.gz", dtype={"insee": str}, keep_default_na=False, na_values=[""])
    d[frozen.CATEGORY] = d[frozen.CATEGORY].fillna("")
    return d


@pytest.fixture(scope="module")
def meta():
    return json.loads((ROOT / "confirm" / "model.json").read_text(encoding="utf-8"))


def test_model_file_and_probe(train, meta):
    f = frozen.load_model(ROOT / "confirm" / "model.pkl", meta["sha256"])
    p = frozen.scores(train.iloc[::50].reset_index(drop=True), f).model
    assert np.allclose(p, meta["probe_every_50th_training_row"], atol=1e-8)
    with pytest.raises(ValueError):
        frozen.load_model(ROOT / "confirm" / "model.pkl", "0")


def test_refit_gives_the_same_model(train, meta):
    f = frozen.fit(train, train.y.to_numpy(bool))
    assert np.allclose(frozen.scores(train.iloc[::50], f).model, meta["probe_every_50th_training_row"], atol=1e-8)


def test_codes_do_not_depend_on_the_other_rows(train, meta):
    f = frozen.load_model(ROOT / "confirm" / "model.pkl", meta["sha256"])
    part = train[train.source == "Photogrammétrie"].iloc[:40]
    assert np.allclose(frozen.scores(part, f).model, frozen.scores(train, f).model.to_numpy()[part.index])
    odd = part.assign(use="Never seen")
    assert np.isnan(frozen.encode(odd, f["categories"])[:, len(frozen.NUMERIC) + 1]).all()


def test_rules_match_the_published_study(train, meta):
    f = frozen.load_model(ROOT / "confirm" / "model.pkl", meta["sha256"])
    t = frozen.per_commune(frozen.scores(train, f), train.y.to_numpy(bool), train.insee.to_numpy()).set_index("insee")
    old = pd.read_csv(ROOT / "results" / "communes.csv", dtype={"insee": str}).set_index("insee").loc[t.index]
    for k in frozen.SIMPLE:
        assert np.allclose(t[k], old[f"ap_{k}"], atol=1e-3)


def test_difference_and_verdict():
    t = pd.DataFrame({"insee": list("abcd"), "model": [.5, .6, .7, .8], "offset": [.4, .5, .6, .7], "raw": [.1, .1, .9, .9]})
    r = frozen.difference(t, "offset")
    assert r["value"] == pytest.approx(.1) and r["low"] == pytest.approx(.1)
    assert frozen.difference(t, ["offset", "raw"])["low"] < r["low"]
    assert frozen.difference(t, "raw", groups=np.array(list("xxyy")))["low"] == pytest.approx(-.15)


def test_analysis_on_made_up_data():
    r = np.random.default_rng(0)
    unit = np.repeat([f"{k:05d}" for k in range(50)], 40)
    y = r.random(2000) < 0.1
    noise = lambda a: y * a + r.random(2000)
    s = pd.DataFrame({"insee": unit, "candidate": (y | (r.random(2000) < 0.4)).astype(int), "model": noise(.9), "offset": noise(.1), "raw": noise(.1), "buffer": noise(.1), "area_only": noise(0)})
    sample = pd.DataFrame({"insee": np.unique(unit), "dep": np.repeat([f"{k:02d}" for k in range(10)], 5), "stratum": ["rural", "urban"] * 25})
    res, t = confirm.analyse(s, y, sample)
    assert res["verdict"] == "confirmed" and res["data"]["positives"] == y.sum() and len(t) == res["data"]["communes_with_positives"]
    same = s.assign(model=s.offset)
    assert confirm.analyse(same, y, sample)[0]["verdict"] == "not confirmed"
    assert json.dumps(res)
