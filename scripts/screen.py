"""Choose the new communes from the cadastre alone (PLAN-2.md). Reads no observed building and no score.

One process; department files are decoded one building at a time, never loaded whole.
"""
import gzip
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import shapely
from build import tidy
from common import CAD, DATA, RAW, ROOT, T0, T1, WORKERS, guard, request
from pyproj import Transformer
from shapely.geometry import shape

from cadint import geo

SEED, MIN_NEW, PER_BAND, PER_DEP, EXTRA, MOVED = 20261230, 60, 2, 4, 8, 0.5
MAINLAND = ["11", "24", "27", "28", "32", "44", "52", "53", "75", "76", "84", "93"]
BANDS = {"rural": (500, 3000), "urban": (8000, 50000)}
OUT = ROOT / "confirm"
CHUNK = 4_000_000


def frame():
    d = pd.read_csv(DATA / "frame.csv.gz", dtype={"insee": str, "dep": str, "region": str})
    d = d[d.region.isin(MAINLAND)]
    d["stratum"] = ""
    for k, b in BANDS.items():
        d.loc[d.population.between(*b), "stratum"] = k
    return d[d.stratum != ""]


def departments(d, rng):
    """One department per region, then EXTRA more at random; never one of the published study."""
    used = set(pd.read_csv(DATA / "sample.csv", dtype=str).dep) | {"90"}
    n = d.groupby(["region", "dep", "stratum"]).size().unstack(fill_value=0)
    pool = n[(n >= PER_BAND).all(axis=1)].reset_index()[["region", "dep"]]
    pool = pool[~pool.dep.isin(used)].sort_values("dep")
    first = [str(rng.choice(pool.dep[pool.region == r])) for r in MAINLAND]
    rest = sorted(set(pool.dep) - set(first))
    return sorted(first + [str(x) for x in rng.choice(rest, EXTRA, replace=False)])


def fetch(date, dep):
    f = RAW / "screen" / f"{date}-{dep}.json.gz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        u = f"{CAD}/{date}/geojson/departements/{dep}/cadastre-{dep}-batiments.json.gz"
        size = int(request(u, rng=(0, 0))[1]["Content-Range"].split("/")[1])
        with ThreadPoolExecutor(WORKERS) as ex, open(f.with_suffix(".tmp"), "wb") as o:
            for b in ex.map(lambda a: request(u, rng=(a, min(a + CHUNK, size) - 1))[2], range(0, size, CHUNK)):
                o.write(b)
        f.with_suffix(".tmp").rename(f)
    return f


def features(path, size=1 << 20):
    """Decode the features of a large GeoJSON file one at a time, whatever its line breaks."""
    dec = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        buf = f.read(size)
        at = buf.index("[", buf.index('"features"')) + 1
        while True:
            while at < len(buf) and buf[at] in ", \r\n\t":
                at += 1
            if buf[at:at + 1] == "]":
                return
            try:
                r, at = dec.raw_decode(buf, at)
            except json.JSONDecodeError:
                more = f.read(size)
                if not more:
                    raise
                buf, at = buf[at:] + more, 0
                continue
            yield r


def buildings(path, wanted):
    """{commune: [polygon as WKB, degrees]} for the wanted communes."""
    out = {c: [] for c in wanted}
    for r in features(path):
        c = r["properties"].get("commune")
        if c in out and r["geometry"]:
            out[c].append(shapely.to_wkb(shape(r["geometry"])))
    assert sum(map(len, out.values())), f"no building parsed from {path}"
    return out


def project(wkb, tr):
    g = shapely.transform(shapely.from_wkb(np.array(wkb, object)), lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    g = tidy(g)
    return g[shapely.area(g) >= 1]


def count(old, new, tr):
    """New 2026 buildings, and how far the cadastre moved between the editions.

    A building stored identically in both editions is covered by itself, so it is never new; only the others are tested.
    When at least 80% are identical, the median move is zero and is not computed.
    """
    if not old or not new:
        return 0, 0.0
    known = set(old)
    changed = [w for w in new if w not in known]
    a = project(old, tr)
    moved = 0.0
    if len(changed) > 0.2 * len(new):
        moved = float(np.median(np.hypot(*geo.estimate(project(new, tr), a)["offset"].T)))
    if not changed:
        return 0, moved
    b = project(changed, tr)
    return int((geo.new_buildings(b, a) & (shapely.area(b) >= 20)).sum()), moved


if __name__ == "__main__":
    d = frame()
    rng = np.random.default_rng(SEED)
    deps = departments(d, rng)
    print("departments", deps, flush=True)
    order = {c: k for k, c in enumerate(rng.permutation(sorted(d.insee[d.dep.isin(deps)])))}
    tr = Transformer.from_crs(4326, 2154, always_xy=True)
    rows = []
    for dep in deps:
        done = RAW / "screen" / f"{dep}.csv"
        if not done.exists():
            guard()
            g = d[d.dep == dep]
            files = [fetch(T0, dep), fetch(T1, dep)]
            old, new = (buildings(f, set(g.insee)) for f in files)
            r = [dict(insee=c, stratum=s, dep=dep, region=q, population=int(p), registered_2023=len(old[c]), registered_2026=len(new[c]),
                      **dict(zip(("new_buildings", "moved_m"), count(old[c], new[c], tr)))) for c, s, q, p in zip(g.insee, g.stratum, g.region, g.population)]
            pd.DataFrame(r).to_csv(done, index=False)
            for f in files:  # downloaded by this script just above
                f.unlink()
        r = pd.read_csv(done, dtype={"insee": str, "dep": str, "region": str})
        ok = (r.new_buildings >= MIN_NEW) & (r.moved_m <= MOVED)
        print(dep, "screened", len(r), "eligible", ok.sum(), "of them urban", (ok & (r.stratum == "urban")).sum(), flush=True)
        rows.append(r)
    r = pd.concat(rows, ignore_index=True)
    r["order"] = r.insee.map(order)
    r["eligible"] = (r.new_buildings >= MIN_NEW) & (r.moved_m <= MOVED)
    r = r.sort_values(["dep", "order"])
    pick = []
    for dep, g in r[r.eligible].groupby("dep"):
        first = pd.concat([g[g.stratum == b].head(PER_BAND) for b in BANDS])
        pick += list(pd.concat([first, g[~g.insee.isin(first.insee)]]).head(PER_DEP).insee)
    r["chosen"] = r.insee.isin(pick)
    OUT.mkdir(exist_ok=True)
    r.to_csv(OUT / "screen.csv", index=False, float_format="%.3f", lineterminator="\n")
    s = r[r.chosen].sort_values("insee")[["insee", "stratum", "dep", "region", "population", "new_buildings", "moved_m"]]
    s.to_csv(OUT / "sample.csv", index=False, float_format="%.3f", lineterminator="\n")
    print(len(s), "communes in", s.dep.nunique(), "departments;", s.stratum.value_counts().to_dict(), "free GB", shutil.disk_usage(ROOT).free // 10**9)
