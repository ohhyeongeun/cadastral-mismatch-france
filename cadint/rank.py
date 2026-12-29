"""Ranking metrics with a commune bootstrap, and the gradient-boosting ranker."""
import numpy as np
import pandas as pd

BOOT, SEED = 2000, 7
NUMERIC = ["area", "compact", "fill", "height", "created_year", "cover_raw", "cover_offset", "cover_buffer", "cross_m2", "parcel_m2",
           "parcel_built", "reg_distance", "reg_100m", "obs_100m", "offset_m"]
CATEGORY = ["nature", "use", "light", "origin", "source"]


def draws(unit, n=BOOT, seed=SEED):
    """How often each unit appears in each bootstrap draw. Same units, same draws: differences stay paired."""
    names, code = np.unique(unit, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    return w, code


def _at_positives(y, score):
    """Order by score; for every positive, the last rank that ties with it."""
    o = np.argsort(-score, kind="stable")
    s = score[o]
    pos = np.flatnonzero(np.asarray(y, bool)[o])
    return o, pos, np.searchsorted(-s, -s[pos], side="right") - 1


def ap(y, score):
    """Average precision; tied scores share the precision at the end of the tie."""
    o, pos, end = _at_positives(y, score)
    return float((np.cumsum(np.asarray(y, float)[o])[end] / (end + 1)).mean()) if len(pos) else np.nan


def boot_ap(y, score, unit):
    """Average precision in each commune draw: only the ranks of positives matter, so count per commune up to them."""
    o, pos, end = _at_positives(y, score)
    w, code = draws(unit)
    c, k = code[o], w.shape[1]
    own = np.zeros((k, len(o)))
    own[c, np.arange(len(o))] = 1
    n = w @ np.cumsum(own, 1)[:, end]
    tp = w @ np.cumsum(own * np.asarray(y, float)[o], 1)[:, end]
    v = w[:, c[pos]]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, v * tp / n, 0).sum(1) / v.sum(1)


def matched_detection(clean, pushed, rule, ref, limit, unit_clean, unit_pushed):
    """Raise the threshold of `rule` until its false-alarm rate is no higher than that of `ref` at `limit`;
    return its detection minus that of `ref`, its detection, and the threshold (first entry: all data; rest: draws)."""
    names = np.unique(unit_clean)
    w = np.vstack([np.ones(len(names), int), draws(unit_clean)[0]])
    wc = w[:, np.searchsorted(names, unit_clean)]
    wp = w[:, np.searchsorted(names, unit_pushed)]
    allowed = wc @ (clean[ref] >= limit)
    o = np.argsort(-clean[rule], kind="stable")
    v = clean[rule][o]
    last = np.append(v[1:] != v[:-1], True)
    used = np.cumsum(wc[:, o], 1)
    t = np.empty(len(w))
    for k in range(len(w)):
        bad = np.flatnonzero(last & (used[k] > allowed[k]))
        # Just above the first value whose inclusion would exceed the allowed false alarms.
        t[k] = np.nextafter(v[bad[0]], np.inf) if len(bad) else limit
    hit = ((pushed[rule][None, :] >= t[:, None]) * wp).sum(1) / wp.sum(1)
    base = (wp @ (pushed[ref] >= limit)) / wp.sum(1)
    return hit - base, hit, t


def boot_ratio(num, den, unit):
    w, code = draws(unit)
    k = w.shape[1]
    a, b = (np.bincount(code, np.asarray(v, float), k) for v in (num, den))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ a) / (w @ b)


def interval(value, draws_):
    d = draws_[np.isfinite(draws_)]
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    return {"value": float(value), "low": float(lo), "high": float(hi)}


def folds(dep):
    """One fold per department. A commune lies in one department, so no commune is split."""
    dep = np.asarray(dep)
    for k in np.unique(dep):
        yield np.flatnonzero(dep != k), np.flatnonzero(dep == k)


def table(d):
    """Model inputs. Rounded, so that last-digit differences between machines do not move a tree split."""
    x = d[NUMERIC].astype(float).round(4)
    for c in CATEGORY:
        x[c] = pd.Categorical(d[c]).codes
    return x.to_numpy()


def fit_fold(x, y, train, test):
    from sklearn.ensemble import HistGradientBoostingClassifier
    mask = [False] * len(NUMERIC) + [True] * len(CATEGORY)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                       early_stopping=False, categorical_features=mask, random_state=0)
    return test, m.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
