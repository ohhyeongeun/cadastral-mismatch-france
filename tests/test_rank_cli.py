import geopandas as gpd
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from cadint import geo, rank
from cadint.cli import main
from test_geo import town


def test_ap_matches_sklearn_with_ties():
    r = np.random.default_rng(0)
    y, s = r.random(500) < 0.2, r.integers(0, 40, 500)
    assert rank.ap(y, s) == pytest.approx(average_precision_score(y, s))


def test_bootstrap_equals_repeating_the_communes():
    r = np.random.default_rng(1)
    unit = np.repeat(["a", "b", "c", "d"], 30)
    y, s = r.random(120) < 0.3, r.random(120).round(2)
    w, code = rank.draws(unit)
    k = w[3][code]
    assert rank.boot_ap(y, s, unit)[3] == pytest.approx(average_precision_score(np.repeat(y, k), np.repeat(s, k)))
    assert rank.boot_ratio(y, np.ones(120), unit)[3] == pytest.approx(np.repeat(y, k).mean())


def test_folds_never_split_a_commune():
    insee = np.repeat([f"{d:02d}{c:03d}" for d in range(5) for c in range(2)], 7)
    seen = []
    for tr, te in rank.folds([i[:2] for i in insee]):
        assert not set(insee[tr]) & set(insee[te])
        seen += list(te)
    assert sorted(seen) == list(range(len(insee)))


def layers(tmp_path):
    """Registered map displaced by (3, -2) m; building 0 is not registered."""
    reg = geo.move(town(8), [200000, 500000])
    obs = geo.move(reg, [-3, 2])
    par = np.array([geo.shapely.box(200000 + x, 500000 + y, 200025 + x, 500025 + y) for x in range(-50, 250, 25) for y in range(-50, 250, 25)], object)
    for n, g in dict(parcels=par, registered=reg[1:], observed=obs).items():
        gpd.GeoDataFrame({"pnu": range(len(g))}, geometry=g, crs=5186).to_file(tmp_path / f"{n}.gpkg")
    return [x for n in ("parcels", "registered", "observed") for x in (f"--{n}", str(tmp_path / f"{n}.gpkg"))]


def test_cli_on_a_korean_grid(tmp_path):
    out = tmp_path / "o.gpkg"
    main(layers(tmp_path) + ["--out", str(out), "--parcel-id", "pnu"])
    d = gpd.read_file(out)
    assert d.unregistered.sum() == 1 and d["rank"].iloc[0] == 1 and d.unregistered.iloc[0]
    assert np.allclose(d[["dx", "dy"]], [3, -2], atol=0.05) and d.crs.to_epsg() == 5186


def test_cli_ignores_copied_rows(tmp_path):
    a = layers(tmp_path)
    main(a + ["--out", str(tmp_path / "o.geojson"), "--copied", "pnu=0"])
    assert not gpd.read_file(tmp_path / "o.geojson").unregistered.any()


def test_cli_refuses_degrees(tmp_path):
    a = layers(tmp_path)
    with pytest.raises(SystemExit, match="projected"):
        main(a + ["--out", str(tmp_path / "o.gpkg"), "--crs", "EPSG:4326"])


def test_matched_detection():
    clean = {"a": np.array([1.0, 2, 3, 9]), "b": np.array([0.0, 0, 0, 6])}
    pushed = {"a": np.array([4.0, 10]), "b": np.array([0.0, 6])}
    dif, hit, t = rank.matched_detection(clean, pushed, "a", "b", 5, np.array(list("xxyy")), np.array(list("xy")))
    assert 3 < t[0] < 3.001 and hit[0] == 1 and dif[0] == 0.5
