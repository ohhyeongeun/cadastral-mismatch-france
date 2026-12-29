"""Download the raw files into raw/ (cached; at most 4 parallel requests).

BD TOPO comes as one archive per department. Only its building layer is kept, cut to the
bounding boxes of the sampled communes, and the archive is then deleted.
"""
import pathlib
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import py7zr
from common import DATA, PILOT, RAW, ROOT, T0, T1, WORKERS, bd_url, cad_url, free_memory_gb, guard, read_layer, request

CHUNK = 4_000_000


def cadastre(job):
    date, insee, layer = job
    f = RAW / date / f"{insee}-{layer}.json.gz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        s, _, b = request(cad_url(date, insee, layer))
        assert s == 200, job
        f.write_bytes(b)


def archive(dep):
    f = RAW / "bdtopo" / f"{dep}.7z"
    if f.exists():
        return f
    parts = RAW / "bdtopo" / f"{dep}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    url = bd_url(dep)
    size = int(request(url, rng=(0, 1))[1]["Content-Range"].split("/")[1])

    def one(a):
        p = parts / str(a)
        if not p.exists():
            q = parts / f"{a}.tmp"
            q.write_bytes(request(url, rng=(a, min(a + CHUNK, size) - 1), timeout=60)[2])
            q.rename(p)

    starts = range(0, size, CHUNK)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, starts))
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as o:
        for a in starts:
            o.write((parts / str(a)).read_bytes())
    tmp.rename(f)
    shutil.rmtree(parts)
    return f


def buildings(dep, communes):
    out = {c: RAW / "bdtopo" / f"{c}.gpkg" for c in communes}
    if all(p.exists() for p in out.values()):
        return
    guard()
    t = time.time()
    arc = archive(dep)
    guard()
    t1 = time.time()
    tmp = pathlib.Path(tempfile.mkdtemp())  # short path: the archive's own folders are long
    with py7zr.SevenZipFile(arc) as z:
        z.extract(tmp, targets=[n for n in z.getnames() if n.split("/")[-1].startswith("BATIMENT.")])
    shp = next(tmp.rglob("BATIMENT.shp"))
    big = sum(p.stat().st_size for p in tmp.rglob("*") if p.is_file()) / 1e9
    for c, p in out.items():
        b = read_layer(RAW / T0 / f"{c}-communes.json.gz").to_crs(2154).total_bounds
        gpd.read_file(shp, bbox=tuple(b)).to_file(p, driver="GPKG")
    shutil.rmtree(tmp)
    size = arc.stat().st_size / 1e9
    arc.unlink()
    print(f"dep {dep}: download {t1 - t:.0f}s, extract {time.time() - t1:.0f}s, archive {size:.2f} GB, layer {big:.2f} GB, free memory {free_memory_gb():.1f} GB, "
          f"free disk {shutil.disk_usage(ROOT).free / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    table = ROOT / "confirm" / "sample.csv" if "--confirm" in sys.argv else DATA / "sample.csv"
    codes = PILOT if "--pilot" in sys.argv else list(pd.read_csv(table, dtype=str).insee)
    jobs = [(T0, c, x) for c in codes for x in ("batiments", "parcelles", "communes")]
    jobs += [(T1, c, "batiments") for c in codes]
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(cadastre, jobs))
    print("cadastre files:", len(jobs), flush=True)
    for dep in sorted({c[:2] for c in codes}):
        buildings(dep, [c for c in codes if c[:2] == dep])
