"""Fit the ranker once on the 24 published communes and save it. Uses only committed data. One process."""
import hashlib
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"

import pandas as pd
from common import DATA, ROOT

from cadint.codec import load
from cadint.frozen import encode, fit, inputs, label, save_model, scores, to_json

OUT = ROOT / "confirm"

if __name__ == "__main__":
    rows = []
    for p in sorted((DATA / "communes").glob("*.npz.xz")):
        z = load(p)
        u, d = inputs(z)
        d.insert(0, "insee", p.name[:5])
        d["y"] = label(z["obs"][u], z["reg"], z["later"]).astype(int)
        rows.append(d)
        print(p.name[:5], len(d), d.y.sum(), flush=True)
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(OUT / "train.csv.gz", index=False, float_format="%.6f", compression={"method": "gzip", "mtime": 0})
    # Fit from the file, so that anyone can repeat the fit from it.
    d = pd.read_csv(OUT / "train.csv.gz", dtype={"insee": str}, keep_default_na=False, na_values=[""])
    d[["nature", "use", "light", "origin", "source"]] = d[["nature", "use", "light", "origin", "source"]].fillna("")
    f = fit(d, d.y.to_numpy(bool))
    save_model(f, OUT / "model.pkl")
    probe = d.iloc[::50].reset_index(drop=True)
    to_json(OUT / "model.json", {"sha256": hashlib.sha256((OUT / "model.pkl").read_bytes()).hexdigest(), "rows": len(d), "positives": int(d.y.sum()),
                                 "communes": int(d.insee.nunique()), "categories": f["categories"], "probe_every_50th_training_row": scores(probe, f).model.round(9).tolist(),
                                 "inputs": encode(d.iloc[:1], f["categories"]).shape[1]})
    print(len(d), d.y.sum())
