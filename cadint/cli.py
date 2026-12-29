"""Command line: list places where the cadastral map and observed buildings disagree.

    cadint --parcels parcels.gpkg --registered registered.gpkg --observed observed.gpkg --out review.gpkg

Every output row is a place to check by survey. It is not a finding about legality or ownership.
"""
import argparse
import sys

import geopandas as gpd
import numpy as np
import shapely

from . import geo
from .codec import polygonal


def read(path, crs, name):
    d = gpd.read_file(path)
    if d.crs is None:
        sys.exit(f"{name}: the file has no coordinate system. Assign one first.")
    if crs is not None:
        d = d.to_crs(crs)
    if not d.crs.is_projected or abs(d.crs.axis_info[0].unit_conversion_factor - 1) > 1e-9:
        sys.exit(f"{name}: needs a projected coordinate system in metres, got {d.crs.name}. "
                 "Use --crs, for example EPSG:5186 (Korea, central belt) or EPSG:2154 (France).")
    d["geometry"] = polygonal(shapely.force_2d(d.geometry.values))
    keep = np.isin(shapely.get_type_id(d.geometry.values), [3, 6]) & (shapely.area(d.geometry.values) > 0)
    if not keep.all():
        print(f"{name}: skipped {(~keep).sum()} rows without a polygon", file=sys.stderr)
    return d[keep].reset_index(drop=True)


def detect(obs, reg, parcels, min_area=20.0, max_cover=0.2, min_cross=5.0, usable=None):
    """Arrays of polygons in, one dict of columns out (a row per observed building)."""
    e = geo.estimate(obs, reg, usable)
    moved = geo.move(obs, e["offset"])
    area = shapely.area(obs)
    cover = geo.covered(moved, reg)
    cross, main = geo.crossing(moved, parcels)
    big = area >= min_area
    return dict(area_m2=area, dx=e["offset"][:, 0], dy=e["offset"][:, 1], cover=cover, cross_m2=cross, parcel=main,
                unregistered=big & (cover < max_cover), crossing=big & (cross >= min_cross), n_pairs=len(e["pairs"][0]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="cadint", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parcels", required=True)
    p.add_argument("--registered", required=True, help="registered building footprints")
    p.add_argument("--observed", required=True, help="building footprints from imagery or survey")
    p.add_argument("--out", required=True, help=".gpkg or .geojson")
    p.add_argument("--crs", help="reproject every layer to this projected system, e.g. EPSG:5186")
    p.add_argument("--parcel-id", help="parcel column to copy to the output")
    p.add_argument("--copied", metavar="COLUMN=VALUE", help="observed rows copied from the registered map; they are neither "
                   "used to estimate the offset nor reported, e.g. ORIGIN_BAT=Cadastre")
    p.add_argument("--min-area", type=float, default=20.0)
    p.add_argument("--max-cover", type=float, default=0.2)
    p.add_argument("--min-cross", type=float, default=5.0)
    a = p.parse_args(argv)
    obs = read(a.observed, a.crs, "observed")
    reg, par = read(a.registered, obs.crs, "registered"), read(a.parcels, obs.crs, "parcels")
    if a.parcel_id and a.parcel_id not in par:
        sys.exit(f"parcels: no column {a.parcel_id}")
    own = np.ones(len(obs), bool)
    if a.copied:
        col, _, val = a.copied.partition("=")
        if col not in obs:
            sys.exit(f"observed: no column {col}")
        own = (obs[col].astype(str) != val).to_numpy()
    r = detect(obs.geometry.values, reg.geometry.values, par.geometry.values, a.min_area, a.max_cover, a.min_cross, own)
    r["unregistered"] &= own
    r["crossing"] &= own
    n = r.pop("n_pairs")
    if n < geo.K_MIN:
        print(f"Only {n} matched buildings: no offset correction was applied.", file=sys.stderr)
    out = gpd.GeoDataFrame(r, geometry=obs.geometry.values, crs=obs.crs)
    if a.parcel_id:
        ids = par[a.parcel_id].astype(str).to_numpy()
        out["parcel"] = np.where(out.parcel >= 0, ids[out.parcel], "")
    out = out[out.unregistered | out.crossing].sort_values(["unregistered", "area_m2"], ascending=False)
    out.insert(0, "rank", range(1, len(out) + 1))
    out.to_file(a.out, driver="GeoJSON" if a.out.lower().endswith("json") else "GPKG")
    print(f"{own.sum()} independent of {len(obs)} observed buildings, {n} matched, median offset "
          f"({np.median(r['dx']):.2f}, {np.median(r['dy']):.2f}) m")
    print(f"To review: {int(r['unregistered'].sum())} without a registered building, "
          f"{int(r['crossing'].sum())} crossing a parcel line -> {a.out}")


if __name__ == "__main__":
    main()
