"""Turn raw/ into one compact file per commune in data/communes/. No detection, no outcome."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shapely
from common import DATA, PILOT, RAW, ROOT, T0, T1, guard, read_layer

from cadint.codec import polygonal, save


def tidy(g):
    """Round to the storage grid first, so that slivers that collapse are dropped here and not on loading."""
    return polygonal(shapely.transform(shapely.force_2d(g), lambda c: np.round(c, 1)))


def read(path):
    d = read_layer(path)
    d = d.to_crs(2154) if d.crs is not None and d.crs.to_epsg() != 2154 else d
    d["geometry"] = tidy(d.geometry.values)
    return d[shapely.area(d.geometry.values) >= 1].reset_index(drop=True)


def text(s):
    return s.fillna("").astype(str).to_numpy(dtype="U")


def day(s):
    return text(s.where(s.notna(), "").astype(str).str[:10])


def one(insee, split=False):
    limit = shapely.union_all(read(RAW / T0 / f"{insee}-communes.json.gz").geometry.values)
    shapely.prepare(limit)
    reg, par = read(RAW / T0 / f"{insee}-batiments.json.gz"), read(RAW / T0 / f"{insee}-parcelles.json.gz")
    later = read(RAW / T1 / f"{insee}-batiments.json.gz")
    obs = read(RAW / "bdtopo" / f"{insee}.gpkg")
    obs = obs[shapely.contains(limit, shapely.centroid(obs.geometry.values))].reset_index(drop=True)
    origin = np.floor(np.array(limit.bounds[:2]))
    out = (NEW / "2023" if split else PILOT_DIR if insee in PILOT else DATA / "communes") / f"{insee}.npz.xz"
    out.parent.mkdir(parents=True, exist_ok=True)
    layers = dict(obs=obs.geometry.values, reg=reg.geometry.values, later=later.geometry.values,
                  parcel=par.geometry.values, limit=np.array([limit], object))
    dates = dict(later_created=day(later.created))
    if split:  # PLAN-2.md: the 2026 layer lives in its own file, which scoring never opens
        (NEW / "2026").mkdir(parents=True, exist_ok=True)
        save(NEW / "2026" / out.name, origin, dict(later=layers.pop("later")), **dates)
        dates = {}
    save(out, origin, layers,
         obs_nature=text(obs.NATURE), obs_use=text(obs.USAGE1), obs_light=text(obs.LEGER), obs_state=text(obs.ETAT),
         obs_height=pd.to_numeric(obs.HAUTEUR, errors="coerce").to_numpy(np.float32),
         obs_origin=text(obs.ORIGIN_BAT), obs_source=text(obs.ACQU_PLANI),
         obs_created=day(obs.DATE_CREAT), obs_modified=day(obs.DATE_MAJ),
         reg_type=text(reg["type"]), **dates)
    return insee, len(obs), len(reg), len(later), len(par), out.stat().st_size


PILOT_DIR = RAW / "pilot"
NEW = ROOT / "confirm" / "data"

if __name__ == "__main__":
    if "--confirm" in sys.argv:  # one process: memory is short
        for c in sorted(pd.read_csv(ROOT / "confirm" / "sample.csv", dtype=str).insee):
            if not (NEW / "2023" / f"{c}.npz.xz").exists() and (RAW / "bdtopo" / f"{c}.gpkg").exists():
                guard()
                print("%s obs %d reg %d later %d parcels %d bytes %d" % one(c, True), flush=True)
        sys.exit()
    codes = PILOT if "--pilot" in sys.argv else list(pd.read_csv(DATA / "sample.csv", dtype=str).insee)
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(one, codes):
            print("%s obs %d reg %d later %d parcels %d bytes %d" % r, flush=True)
