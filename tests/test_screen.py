import gzip
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from screen import departments, features, frame  # noqa: E402

import numpy as np  # noqa: E402


def test_features_in_chunks(tmp_path):
    want = [{"type": "Feature", "properties": {"commune": f"{k:05d}", "t": "]},{"}, "geometry": None} for k in range(200)]
    for n, sep in enumerate((",", ",\n")):
        f = tmp_path / f"{n}.gz"
        f.write_bytes(gzip.compress(('{"type":"FeatureCollection","features":[' + sep.join(map(json.dumps, want)) + "]}").encode()))
        for size in (97, 1000, 1 << 20):
            assert list(features(f, size)) == want


def test_departments_are_new_and_cover_the_regions():
    d = frame()
    deps = departments(d, np.random.default_rng(20261230))
    assert len(set(deps)) == 20 and not set(deps) & {"90", "77", "36", "49"}
    assert d[d.dep.isin(deps)].region.nunique() == 12
