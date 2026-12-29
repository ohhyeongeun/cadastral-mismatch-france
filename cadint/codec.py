"""Compact storage: polygons as delta-coded 0.1 m integers in an xz-compressed npz."""
import io
import lzma

import numpy as np
import shapely

SCALE = 10  # units per metre


def polygonal(g):
    """Keep only the polygonal part of each geometry, repaired."""
    g = np.array(g, dtype=object)
    bad = ~shapely.is_valid(g)
    g[bad] = shapely.buffer(g[bad], 0)
    return g


def pack(geoms, origin):
    geoms = shapely.force_2d(np.asarray(geoms, object))
    multi = np.array([shapely.multipolygons(shapely.get_parts(g)) for g in geoms], object)
    _, c, off = shapely.to_ragged_array(multi) if len(multi) else (0, np.zeros((0, 2)), [np.zeros(1, int)] * 3)
    q = np.rint((c - origin) * SCALE).astype(np.int32)
    d = np.diff(q, axis=0, prepend=np.zeros((1, 2), np.int32)).astype("<i4")
    return dict(x=_split(d[:, 0]), y=_split(d[:, 1]), **{f"o{k}": np.diff(o).astype(np.uint32) for k, o in enumerate(off)})


def _split(v):
    return v.astype("<i4").view(np.uint8).reshape(-1, 4).T.copy()


def _join(b):
    return b.T.copy().reshape(-1).view("<i4")


def unpack(d, origin):
    c = np.column_stack([np.cumsum(_join(d["x"])), np.cumsum(_join(d["y"]))]) / SCALE + origin
    off = tuple(np.concatenate([[0], np.cumsum(d[f"o{k}"].astype(np.int64))]) for k in range(3))
    if len(off[2]) == 1:
        return np.zeros(0, object)
    return polygonal(shapely.from_ragged_array(shapely.GeometryType.MULTIPOLYGON, c, off))


def save(path, origin, layers, **arrays):
    """layers: {name: geometries}; arrays: anything else numpy can store without pickling."""
    out = {f"{n}__{k}": v for n, g in layers.items() for k, v in pack(g, origin).items()}
    b = io.BytesIO()
    np.savez(b, origin=np.asarray(origin, float), **out, **arrays)
    path.write_bytes(lzma.compress(b.getvalue(), preset=6))


def load(path):
    z = np.load(io.BytesIO(lzma.decompress(path.read_bytes())), allow_pickle=False)
    names = {k.split("__")[0] for k in z.files if "__" in k}
    out = {k: z[k] for k in z.files if "__" not in k}
    for n in names:
        out[n] = unpack({k.split("__")[1]: z[k] for k in z.files if k.startswith(n + "__")}, z["origin"])
    return out
