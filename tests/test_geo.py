import numpy as np
import pytest
import shapely
from shapely import box

from cadint import geo
from cadint.codec import load, save


def town(n=12, pitch=25, seed=0):
    """A grid of buildings of varied size and place, so that matching is not trivially periodic."""
    r = np.random.default_rng(seed)
    g = []
    for i in range(n):
        for j in range(n):
            x, y = i * pitch + r.uniform(-4, 4), j * pitch + r.uniform(-4, 4)
            g.append(box(x, y, x + r.uniform(7, 14), y + r.uniform(7, 14)))
    return np.array(g, object)


@pytest.mark.parametrize("shift", [(0, 0), (1.5, -0.7), (-6, 8), (10, 0)])
def test_offset_recovered(shift):
    reg = town()
    obs = geo.move(reg, -np.array(shift, float))
    e = geo.estimate(obs, reg)
    assert np.allclose(e["offset"], shift, atol=0.05)
    assert (e["pairs"][0] == e["pairs"][1]).all() and len(e["pairs"][0]) == len(reg)


def test_offset_robust_to_noise_and_missing():
    r = np.random.default_rng(1)
    reg = town(15)
    obs = geo.move(reg, r.normal(0, 0.5, (len(reg), 2)) - [3, 2])
    e = geo.estimate(obs, reg[r.random(len(reg)) > 0.3])
    assert np.hypot(*(np.median(e["offset"], axis=0) - [3, 2])) < 0.3


def test_local_offset_leaves_itself_out_and_falls_back():
    p = np.column_stack([np.arange(11.0), np.zeros(11)])
    d = np.zeros((11, 2))
    d[0] = 1000
    assert np.allclose(geo.local_offset(p[:1], p, d, [0]), 0)
    assert np.allclose(geo.local_offset([[1e6, 0]], p, d), 0)       # commune median
    assert np.allclose(geo.local_offset(p, p[:3], d[:3] + 5), 0)    # too few pairs: no correction


def test_match_needs_similar_area_and_is_mutual():
    a = np.array([box(0, 0, 10, 10), box(1, 1, 11, 11)], object)
    b = np.array([box(0, 0, 10, 10), box(0, 0, 40, 40)], object)
    i, j = geo.match(geo.xy(a), geo.xy(b), shapely.area(a), shapely.area(b))
    assert list(i) == [0] and list(j) == [0]


def test_covered_counts_union_once_and_grows():
    a = np.array([box(0, 0, 10, 10), box(100, 100, 110, 110)], object)
    b = np.array([box(0, 0, 5, 10), box(0, 0, 5, 10), box(12, 0, 20, 10)], object)
    assert np.allclose(geo.covered(a, b), [0.5, 0])
    assert np.allclose(geo.covered(a, b, 2.0), [0.7, 0])
    assert np.allclose(geo.covered(a, b[:0]), 0)


def test_crossing():
    par = np.array([box(0, 0, 20, 20), box(20, 0, 40, 20)], object)
    a = np.array([box(5, 5, 15, 15), box(13, 5, 23, 15), box(13, 15, 19, 25), box(90, 90, 99, 99)], object)
    c, m = geo.crossing(a, par)
    assert np.allclose(c, [0, 30, 30, 0]) and list(m) == [0, 0, 0, -1]
    assert np.allclose(geo.crossing(a, par, 2.0)[0][:2], [0, 6])


def test_new_buildings_and_overlaps():
    old = np.array([box(0, 0, 10, 10)], object)
    later = np.array([box(1, 0, 11, 10), box(50, 0, 60, 10)], object)
    assert list(geo.new_buildings(later, old)) == [False, True]
    a, b = geo.overlaps(np.array([box(52, 0, 62, 10), box(59, 0, 69, 10)], object), later)
    assert list(a) == [True, False] and list(b) == [False, True]


def test_codec_roundtrip(tmp_path):
    g = town(4)
    g[0] = shapely.MultiPolygon([box(0, 0, 9, 9).difference(box(3, 3, 5, 5)), box(20, 20, 25, 25)])
    f = tmp_path / "a.npz.xz"
    save(f, [600000.0, 6800000.0], dict(g=geo.move(g, [600000, 6800000]), none=g[:0]), k=np.array(["é", "b"]))
    z = load(f)
    assert len(z["none"]) == 0 and list(z["k"]) == ["é", "b"]
    back = geo.move(z["g"], [-600000, -6800000])
    assert np.allclose(shapely.area(back), shapely.area(g), atol=3)
    assert (shapely.hausdorff_distance(back, g) < 0.08).all()
