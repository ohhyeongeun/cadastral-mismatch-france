"""Geometry core: match two building layers, estimate their local offset, score disagreement.

All coordinates are metres in one projected CRS. An offset is the vector that moves an *observed*
building into the frame of the *registered* map (registered minus observed).
"""
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from shapely import STRtree

SEARCH = 20.0      # coarse voting radius, m
RADIUS = 8.0       # matching radius after the coarse shift, m
RATIO = 0.6        # smallest allowed area ratio of a matched pair
K, K_MIN, K_DIST = 30, 10, 500.0  # neighbours, fewest neighbours, their largest distance (m)


def xy(geoms):
    c = shapely.centroid(geoms)
    return np.column_stack([shapely.get_x(c), shapely.get_y(c)]).reshape(-1, 2)


def move(geoms, d):
    """Translate each geometry by its own row of d."""
    geoms = np.asarray(geoms, dtype=object)
    if len(geoms) == 0:
        return geoms
    d = np.broadcast_to(np.asarray(d, float), (len(geoms), 2))
    c, idx = shapely.get_coordinates(geoms, return_index=True)
    return shapely.set_coordinates(geoms.copy(), c + d[idx])


def coarse_shift(obs_xy, reg_xy, search=SEARCH):
    """Commune-wide shift: the mode of all centroid differences closer than `search`."""
    if len(obs_xy) < 20 or len(reg_xy) < 20:
        return np.zeros(2)
    hits = cKDTree(reg_xy).query_ball_point(obs_xy, search)
    i = np.repeat(np.arange(len(obs_xy)), [len(h) for h in hits])
    if len(i) < 20:
        return np.zeros(2)
    d = reg_xy[np.concatenate([h for h in hits if h]).astype(int)] - obs_xy[i]
    edges = np.arange(-search - 0.5, search + 1.0)
    h = gaussian_filter(np.histogram2d(d[:, 0], d[:, 1], [edges, edges])[0], 1.0)
    a, b = np.unravel_index(h.argmax(), h.shape)
    peak = np.array([edges[a] + 0.5, edges[b] + 0.5])
    near = np.hypot(*(d - peak).T) < 2.5
    return np.median(d[near], axis=0) if near.any() else peak


def match(obs_xy, reg_xy, obs_area, reg_area, shift=(0, 0), radius=RADIUS, ratio=RATIO):
    """Mutual nearest centroids after `shift`, close in area. Returns index arrays (obs, reg)."""
    if len(obs_xy) == 0 or len(reg_xy) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    p = obs_xy + np.asarray(shift)
    dist, j = cKDTree(reg_xy).query(p)
    back = cKDTree(p).query(reg_xy)[1]
    i = np.arange(len(p))
    r = obs_area / reg_area[j]
    ok = (back[j] == i) & (dist <= radius) & (r >= ratio) & (r <= 1 / ratio)
    return i[ok], j[ok]


def local_offset(q, pair_xy, pair_d, self_index=None, k=K, k_min=K_MIN, dist=K_DIST):
    """Median offset of the nearest matched pairs around each point of q.

    self_index[n] is the pair that point n itself belongs to (-1 for none); it is not used for n.
    """
    q = np.asarray(q, float).reshape(-1, 2)
    if len(pair_xy) < k_min:
        return np.zeros((len(q), 2))
    out = np.tile(np.median(pair_d, axis=0), (len(q), 1))
    if len(q) == 0:
        return out
    r, j = cKDTree(pair_xy).query(q, k=min(k + 1, len(pair_xy)), distance_upper_bound=dist)
    ok = np.isfinite(r)
    if self_index is not None:
        ok &= j != np.asarray(self_index)[:, None]
    ok &= np.cumsum(ok, axis=1) <= k
    d = np.vstack([pair_d, [np.nan, np.nan]])[np.where(ok, j, len(pair_d))]
    enough = ok.sum(1) >= k_min
    out[enough] = np.nanmedian(d[enough], axis=1)
    return out


def estimate(obs, reg, usable=None):
    """Offset at every observed building. `usable` marks buildings allowed to vote."""
    oxy, rxy = xy(obs), xy(reg)
    oa, ra = shapely.area(obs), shapely.area(reg)
    use = np.arange(len(obs)) if usable is None else np.flatnonzero(usable)
    shift = coarse_shift(oxy[use], rxy)
    i, j = match(oxy[use], rxy, oa[use], ra, shift)
    i = use[i]
    d = rxy[j] - oxy[i]
    self_index = np.full(len(obs), -1)
    self_index[i] = np.arange(len(i))
    return dict(offset=local_offset(oxy, oxy[i], d, self_index), pairs=(i, j), coarse=shift, pair_d=d)


def _inter(a, b, tree=None):
    """Index pairs with a positive-area intersection, and the intersections."""
    i, j = (tree or STRtree(b)).query(a, predicate="intersects")
    # A footprint inside b is its own intersection; the test is far cheaper than cutting a detailed parcel.
    shapely.prepare(b)
    g = a[i]
    cut = ~shapely.contains_properly(b[j], g)
    g[cut] = shapely.intersection(g[cut], b[j[cut]])
    ok = shapely.area(g) > 0
    return i[ok], j[ok], g[ok]


def covered(a, b, grow=0.0):
    """Share of each geometry in a covered by the union of b (grown by `grow` metres)."""
    a, b = np.asarray(a, object), np.asarray(b, object)
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a))
    if grow:
        # Grow only what can matter.
        near = np.unique(STRtree(b).query(a, predicate="dwithin", distance=grow)[1])
        b = shapely.buffer(b[near], grow, quad_segs=4)
        if len(b) == 0:
            return np.zeros(len(a))
    i, _, g = _inter(a, b)
    out = np.zeros(len(a))
    if len(i) == 0:
        return out
    order = np.argsort(i, kind="stable")
    i, g = i[order], g[order]
    u, start, n = np.unique(i, return_index=True, return_counts=True)
    single = n == 1
    out[u[single]] = shapely.area(g[start[single]])
    for m, s, c in zip(u[~single], start[~single], n[~single]):
        out[m] = shapely.area(shapely.union_all(g[s:s + c]))
    return np.clip(out / shapely.area(a), 0, 1)


def crossing(a, parcels, shrink=0.0, tree=None):
    """Area of each footprint outside the parcel that holds most of it, and that parcel's index (-1: none).

    Land without a parcel (streets, water) counts as outside. A footprint that touches no parcel gets 0:
    there is no parcel for it to cross out of.
    """
    a, parcels = np.asarray(a, object), np.asarray(parcels, object)
    if shrink:
        a = shapely.buffer(a, -shrink, quad_segs=4)
    area = shapely.area(a)
    best, main = np.zeros(len(a)), np.full(len(a), -1)
    i, j, g = _inter(a, parcels, tree)
    if len(i):
        s = shapely.area(g)
        o = np.argsort(s, kind="stable")
        best[i[o]], main[i[o]] = s[o], j[o]
    return np.where(main >= 0, np.maximum(area - best, 0), 0.0), main


def new_buildings(later, earlier, grow=2.0, limit=0.5):
    """Later registered buildings of which less than `limit` was already covered by the earlier map."""
    return covered(later, earlier, grow) < limit


def overlaps(a, b, share=0.3):
    """For each a: does any b intersect it by at least `share` of the smaller of the two? Also the b's hit."""
    a, b = np.asarray(a, object), np.asarray(b, object)
    hit_a, hit_b = np.zeros(len(a), bool), np.zeros(len(b), bool)
    if len(a) and len(b):
        i, j, g = _inter(a, b)
        ok = shapely.area(g) >= share * np.minimum(shapely.area(a)[i], shapely.area(b)[j])
        hit_a[i[ok]], hit_b[j[ok]] = True, True
    return hit_a, hit_b
