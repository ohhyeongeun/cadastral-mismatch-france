"""Shared settings and a polite HTTP helper (at most 4 requests at once, generic agent)."""
import gzip
import io
import os
import pathlib
import shutil
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DATA = ROOT / "data"
UA = "cadastre-study/1.0"
T_OBS, T0, T1 = "2023-03-15", "2023-04-01", "2026-09-01"
PILOT = ["90010"]  # used for debugging and design; never in the sample
WORKERS = 4
CAD = "https://cadastre.data.gouv.fr/data/etalab-cadastre"


def cad_url(date, insee, layer):
    return f"{CAD}/{date}/geojson/communes/{insee[:2]}/{insee}/cadastre-{insee}-{layer}.json.gz"


def bd_url(dep):
    n = f"BDTOPO_3-3_TOUSTHEMES_SHP_LAMB93_D{dep.zfill(3)}_{T_OBS}"
    return f"https://data.geopf.fr/telechargement/download/BDTOPO/{n}/{n}.7z"


def request(url, rng=None, timeout=60, tries=6):
    """Return (status, headers, body). A 404 is returned, other failures are retried."""
    headers = {"User-Agent": UA}
    if rng:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                if rng and (r.status != 206 or len(body) != rng[1] - rng[0] + 1):
                    raise OSError(f"short or unranged reply ({r.status}, {len(body)} bytes)")
                return r.status, r.headers, body
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, e.headers, b""
            err = e
        except OSError as e:
            err = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


def read_layer(path):
    """Read a vector file, including .json.gz."""
    import geopandas as gpd
    return gpd.read_file(io.BytesIO(gzip.decompress(path.read_bytes())) if path.suffix == ".gz" else path)


def free_memory_gb():
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]
        m = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.b / 2**30
    return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2**20


def guard(disk_gb=6.0, memory_gb=0.7, patience_s=1200):
    """Stop when the disk is short; wait for memory, then stop if it stays short."""
    if shutil.disk_usage(ROOT).free < disk_gb * 2**30:
        raise SystemExit(f"stopped: less than {disk_gb} GB of disk is free")
    end = time.time() + patience_s
    while free_memory_gb() < memory_gb:
        if time.time() > end:
            raise SystemExit(f"stopped: less than {memory_gb} GB of memory is free")
        time.sleep(20)
