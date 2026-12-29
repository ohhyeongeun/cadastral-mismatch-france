"""The frozen comparison of PLAN-2.md: inputs, model, scores and label, kept apart from one another."""
import hashlib
import io
import json
import pickle

import numpy as np
import pandas as pd
import shapely

from . import geo
from .rank import CATEGORY, NUMERIC, ap
from .study import MAX_COVER, MIN_AREA, covers, features

METHODS = ("model", "offset", "raw", "buffer", "area_only")
SIMPLE = METHODS[1:]


def inputs(z):
    """Ranker inputs for the universe of one commune. Reads the two 2023 layers and never z['later']."""
    obs = z["obs"]
    copied = z["obs_origin"] == "Cadastre"
    inner = shapely.buffer(z["limit"][0], -10)
    shapely.prepare(inner)
    u = ~copied & (shapely.area(obs) >= MIN_AREA) & shapely.contains(inner, shapely.centroid(obs))
    est = geo.estimate(obs, z["reg"], ~copied)
    cov = covers(obs[u], est["offset"][u], z["reg"])
    return u, pd.DataFrame(features(z, u, est, cov))


def label(obs, reg, later):
    """The published outcome: a later building that is new against the 2023 map appears at the place."""
    return geo.overlaps(obs, later[geo.new_buildings(later, reg)])[0]


def encode(d, categories):
    """Numbers for the model. A category that the old communes never had becomes missing."""
    x = d[NUMERIC].astype(float).round(4)
    for c in CATEGORY:
        code = pd.Categorical(d[c].astype(str), categories=categories[c]).codes.astype(float)
        x[c] = np.where(code < 0, np.nan, code)
    return x.to_numpy()


def fit(d, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    categories = {c: sorted(d[c].astype(str).unique()) for c in CATEGORY}
    mask = [False] * len(NUMERIC) + [True] * len(CATEGORY)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                       early_stopping=False, categorical_features=mask, random_state=0)
    return {"model": m.fit(encode(d, categories), y), "categories": categories}


def save_model(frozen, path):
    path.write_bytes(pickle.dumps(frozen))


def load_model(path, sha256):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != sha256:
        raise ValueError("the frozen model file is not the committed one")
    return pickle.loads(b)


def scores(d, frozen):
    """One column per method; higher means earlier in the list."""
    area = np.minimum(d["area"].to_numpy(float), 9e6)
    s = {"model": frozen["model"].predict_proba(encode(d, frozen["categories"]))[:, 1]}
    for r in ("offset", "raw", "buffer"):
        s[r] = np.where(d[f"cover_{r}"].to_numpy() < MAX_COVER, 1e7, 0.0) + area
    s["area_only"] = area
    return pd.DataFrame(s).round(9)


def digest(frame):
    b = io.StringIO()
    frame.to_csv(b, index=False, float_format="%.6f", lineterminator="\n")
    return hashlib.sha256(b.getvalue().encode()).hexdigest()


def per_commune(s, y, unit, top=20):
    """AP of every method in every commune that has a positive."""
    rows = []
    for c in np.unique(unit):
        m = unit == c
        if y[m].any():
            r = {"insee": c, "n": int(m.sum()), "positives": int(y[m].sum())}
            for k in METHODS:
                v = s[k].to_numpy()[m]
                r[k] = ap(y[m], v)
                r[f"top{top}_{k}"] = float(y[m][np.argsort(-v, kind="stable")[:top]].mean())
            rows.append(r)
    return pd.DataFrame(rows)


def draws(groups, n, seed):
    """Weights of each row when whole groups are redrawn."""
    names, code = np.unique(groups, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    return w[:, code]


def difference(t, against, groups=None, n=10_000, seed=20261230, prefix=""):
    """Mean over communes of AP(model) minus AP(rule), with a 95% percentile interval.

    `against` may name several rules: the best mean among them is then picked again in every draw.
    """
    w = draws(t.insee if groups is None else groups, n, seed)
    total = w.sum(1)
    mean = lambda k: (w @ t[prefix + k].to_numpy()) / total
    rules = [against] if isinstance(against, str) else list(against)
    d = mean("model") - np.max([mean(k) for k in rules], axis=0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    value = t[prefix + "model"].mean() - max(t[prefix + k].mean() for k in rules)
    return {"value": float(value), "low": float(lo), "high": float(hi), "communes": len(t)}


def to_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
