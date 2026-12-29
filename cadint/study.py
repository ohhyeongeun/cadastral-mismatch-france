"""Per-commune measurements for the French validation. Definitions: PLAN.md."""
import zlib

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from shapely import STRtree

from . import geo
from .codec import load

MIN_AREA, MAX_COVER, MIN_CROSS, BUFFER = 20.0, 0.2, 5.0, 2.0
GROWS = (1.0, 2.0, 3.0, 5.0)
SHIFTS, PUSHES = (0, 2, 5, 10), (2, 4, 6)
RULES = ("raw", "buffer", "offset")


def covers(obs, offset, reg, grows=(BUFFER,)):
    out = {"raw": geo.covered(obs, reg), "offset": geo.covered(geo.move(obs, offset), reg)}
    for g in grows:
        out["buffer" if g == BUFFER else f"buffer{g:g}"] = geo.covered(obs, reg, g)
    return out


def crossings(obs, offset, parcels, tree):
    return {"raw": geo.crossing(obs, parcels, 0, tree)[0], "buffer": geo.crossing(obs, parcels, BUFFER, tree)[0],
            "offset": geo.crossing(geo.move(obs, offset), parcels, 0, tree)[0]}


def features(z, u, est, cov):
    """Ranker inputs, from the two 2023 layers only."""
    obs = z["obs"][u]
    moved = geo.move(obs, est["offset"][u])
    area, per = shapely.area(obs), shapely.length(obs)
    regs, par = STRtree(z["reg"]), STRtree(z["parcel"])
    c, rxy, oxy = geo.xy(moved), geo.xy(z["reg"]), geo.xy(z["obs"])
    cross, main = geo.crossing(moved, z["parcel"], 0, par)
    pa = np.where(main >= 0, shapely.area(z["parcel"])[main], np.nan)
    built = np.full(len(obs), np.nan)
    has = main >= 0
    built[has] = geo.covered(z["parcel"][main[has]], z["reg"])
    box = shapely.minimum_rotated_rectangle(obs)
    near = np.full(len(obs), np.nan)
    if len(z["reg"]):
        i, d = regs.query_nearest(moved, return_distance=True, all_matches=False)
        near[i[0]] = d
    count = lambda t, q, r: cKDTree(t).query_ball_point(q, r, return_length=True) if len(t) else np.zeros(len(q))
    year = pd.to_numeric(pd.Series(z["obs_created"][u]).str[:4], errors="coerce").to_numpy()
    return dict(area=area, compact=4 * np.pi * area / per**2, fill=area / shapely.area(box), height=z["obs_height"][u],
                created_year=year, cover_raw=cov["raw"], cover_offset=cov["offset"], cover_buffer=cov["buffer"],
                cross_m2=cross, parcel_m2=pa, parcel_built=built, reg_distance=near, reg_100m=count(rxy, c, 100),
                obs_100m=count(oxy, geo.xy(obs), 100) - 1, offset_m=np.hypot(*est["offset"][u].T),
                nature=z["obs_nature"][u], use=z["obs_use"][u], light=z["obs_light"][u],
                origin=z["obs_origin"][u], source=z["obs_source"][u])


def commune(path):
    insee = path.name.split(".")[0]
    z = load(path)
    rng = np.random.default_rng(zlib.crc32(insee.encode()))
    obs, reg, later, parcels = z["obs"], z["reg"], z["later"], z["parcel"]
    ptree = STRtree(parcels)
    area = shapely.area(obs)
    copied = z["obs_origin"] == "Cadastre"
    inner = shapely.buffer(z["limit"][0], -10)
    shapely.prepare(inner)
    inside = shapely.contains(inner, shapely.centroid(obs))
    u = ~copied & (area >= MIN_AREA) & inside
    est = geo.estimate(obs, reg, ~copied)
    cov = covers(obs[u], est["offset"][u], reg, GROWS)
    # Deviation D1: the estimator first planned, in which shifted cadastre copies vote too.
    planned = geo.estimate(obs, reg, z["obs_source"] != "BDParcellaire")
    cov["copies"] = geo.covered(geo.move(obs[u], planned["offset"][u]), reg)

    # Outcome: compares the two cadastre editions; no offset estimate enters it.
    new = geo.new_buildings(later, reg)
    y, _ = geo.overlaps(obs[u], later[new])
    # Same label, but every comparison made after estimating the offset between the layers.
    back = geo.estimate(later, reg)
    new2 = geo.new_buildings(geo.move(later, back["offset"]), reg, 0.0)
    fwd = geo.estimate(obs, later, ~copied)
    y2, _ = geo.overlaps(geo.move(obs[u], fwd["offset"][u]), later[new2])
    row = pd.DataFrame(features(z, u, est, cov) | {f"cover_{k}": v for k, v in cov.items()})
    row.insert(0, "insee", insee)
    row["y"], row["y_aligned"] = y, y2

    # Recall-like: of all later new buildings, which were on the 2023 candidate lists?
    target = new & (shapely.area(later) >= MIN_AREA) & shapely.contains(inner, shapely.centroid(later))
    recall = {"new_later": int(target.sum()), "seen_any": int(geo.overlaps(later[target], obs)[0].sum()),
              "seen_universe": int(geo.overlaps(later[target], obs[u])[0].sum())}
    for r in RULES:
        recall[f"seen_{r}"] = int(geo.overlaps(later[target], obs[u][cov[r] < MAX_COVER])[0].sum())

    # Boundary crossings in the universe.
    cr = crossings(obs[u], est["offset"][u], parcels, ptree)
    cross = {r: int((cr[r] >= MIN_CROSS).sum()) for r in RULES}
    pi, pj = est["pairs"]
    ok = u[pi]
    pi, pj = pi[ok], pj[ok]
    own, main = geo.crossing(reg[pj], parcels, 0, ptree)
    clean = (own < 1.0) & (main >= 0)
    ci, cj, cm = pi[clean], pj[clean], main[clean]
    cl = crossings(obs[ci], est["offset"][ci], parcels, ptree)
    cross |= {"clean_n": len(ci)} | {f"clean_{r}": int((cl[r] >= MIN_CROSS).sum()) for r in RULES}

    # Test 3: push the building out of its parcel by a known distance.
    pick = rng.permutation(len(ci))[:300]
    push, pushed = [], {}
    if len(pick):
        i, j, m = ci[pick], cj[pick], cm[pick]
        edge = shapely.boundary(parcels[m])
        line = shapely.shortest_line(shapely.centroid(reg[j]), edge)
        p = shapely.get_coordinates(line).reshape(-1, 2, 2)
        w = p[:, 1] - p[:, 0]
        w /= np.maximum(np.hypot(*w.T), 1e-9)[:, None]
        # Reach of the registered footprint along that direction, measured from its centroid.
        c, idx = shapely.get_coordinates(reg[j], return_index=True)
        along = np.einsum("ij,ij->i", c - p[idx, 0], w[idx])
        reach = np.full(len(j), -np.inf)
        np.maximum.at(reach, idx, along)
        gap = shapely.length(line) - reach
        for s in PUSHES:
            g = geo.move(obs[i], w * (gap + s)[:, None])
            q = crossings(g, est["offset"][i], parcels, ptree)
            pushed[s] = q
            push.append({"insee": insee, "push": s, "n": len(i)} | {r: int((q[r] >= MIN_CROSS).sum()) for r in RULES})

    # Tests 1 and 2: shift the registered map, and delete a known 5% of its buildings.
    ang = rng.uniform(0, 2 * np.pi)
    good = np.flatnonzero(geo.covered(obs[pi], reg) >= 0.5)
    gone = rng.permutation(good)[: max(1, round(0.05 * len(good)))] if len(good) else good
    keep = np.ones(len(reg), bool)
    keep[pj[gone]] = False
    known = []
    for s in SHIFTS:
        t = np.array([np.cos(ang), np.sin(ang)]) * s
        r1 = geo.move(reg, t)
        e = est if s == 0 else geo.estimate(obs, r1, ~copied)
        c = cov if s == 0 else covers(obs[u], e["offset"][u], r1)
        e2 = geo.estimate(obs, r1[keep], ~copied)
        d = covers(obs[pi[gone]], e2["offset"][pi[gone]], r1[keep])
        err = np.hypot(*(e["offset"][u] - est["offset"][u] - t).T)
        known.append({"insee": insee, "shift": s, "error_median": float(np.median(err)) if len(err) else np.nan,
                      "error_p95": float(np.percentile(err, 95)) if len(err) else np.nan, "universe": int(u.sum()),
                      "deleted": len(gone)} | {f"cand_{r}": int((c[r] < MAX_COVER).sum()) for r in RULES}
                     | {f"found_{r}": int((d[r] < MAX_COVER).sum()) for r in RULES})

    off = np.hypot(*est["offset"][u].T)
    before, after = est["pair_d"], est["pair_d"] - est["offset"][est["pairs"][0]]
    big = area >= MIN_AREA
    info = {"insee": insee, "observed": len(obs), "registered": len(reg), "later": len(later), "parcels": len(parcels),
            "copied_share": float(copied[big].mean()), "unadjusted_share": float((z["obs_source"] == "BDParcellaire")[big].mean()),
            "universe": int(u.sum()), "positives": int(y.sum()), "positives_aligned": int(y2.sum()),
            "pairs": len(before), "planned_vs_used_m": float(np.median(np.hypot(*(planned["offset"][u] - est["offset"][u]).T))), "offset_median": float(np.median(off)), "offset_p90": float(np.percentile(off, 90)),
            "residual_before": float(np.median(np.hypot(*before.T))), "residual_after": float(np.median(np.hypot(*after.T))),
            "cadastre_moved": float(np.median(np.hypot(*back["offset"].T))),
            "latest_record": max([*z["obs_created"], *z["obs_modified"]]),
            "new_by_date": int((z["later_created"][target] > "2023-04-01").sum())}
    return {"rows": row, "info": info | recall | {f"cross_{k}": v for k, v in cross.items()}, "known": known, "push": push,
            "clean_m2": cl, "pushed_m2": pushed}
