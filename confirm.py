"""PLAN-2.md: the frozen ranker against simple rules on new communes. Offline, from confirm/.

    uv run --locked python confirm.py            # everything; checks the scores against the committed hash
    uv run --locked python confirm.py --scores   # only scores, never opening the 2026 layer
"""
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

from cadint.codec import load
from cadint.frozen import METHODS, SIMPLE, difference, digest, inputs, label, load_model, per_commune, scores, to_json
from cadint.rank import ap, boot_ap
from cadint.study import MAX_COVER

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")
    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *args, **kwargs): return self
        def __enter__(self): return self
        def __exit__(self, *exc): return False
    sys.modules["orx_run"] = _Off()
    import orx_run as orx

ROOT = pathlib.Path(__file__).resolve().parent
HOME = ROOT / "confirm"
EDITION, LAST_RECORD = "2023-03-15", "2023-03-16"  # deviation D3: some records carry the day after the edition's date
WORKERS = int(os.environ.get("CONFIRM_WORKERS", "2"))


def score_one(insee):
    z = load(HOME / "data" / "2023" / f"{insee}.npz.xz")
    assert "later" not in z
    u, d = inputs(z)
    meta = json.loads((HOME / "model.json").read_text(encoding="utf-8"))
    s = scores(d, load_model(HOME / "model.pkl", meta["sha256"])) if len(d) else pd.DataFrame({k: [] for k in METHODS})
    s.insert(0, "candidate", (d["cover_offset"].to_numpy() < MAX_COVER).astype(int) if len(d) else [])
    s.insert(0, "insee", insee)
    latest = max([*z["obs_created"], *z["obs_modified"]])
    return s, z["obs"][u], z["reg"], latest


def label_one(args):
    insee, obs, reg = args
    return label(obs, reg, load(HOME / "data" / "2026" / f"{insee}.npz.xz")["later"])


def one(insee, with_label):
    s, obs, reg, latest = score_one(insee)
    return insee, s, latest, label_one((insee, obs, reg)) if with_label else None


def analyse(s, y, sample, late=()):
    """All results of the plan, from scores, labels and the list of communes. `late`: communes with a record dated after the edition."""
    unit = s.insee.to_numpy()
    info = sample.set_index("insee")
    t = per_commune(s, y, unit)
    t["dep"], t["stratum"] = info.dep.reindex(t.insee).to_numpy(), info.stratum.reindex(t.insee).to_numpy()
    t["base_rate"] = t.positives / t.n
    primary = difference(t, "offset")
    checks = {f"against_{k}": difference(t, k) for k in SIMPLE if k != "offset"}
    checks["against_best_of_four_repicked"] = difference(t, SIMPLE)
    checks["bootstrap_over_departments"] = difference(t, "offset", t.dep) | {"departments": int(t.dep.nunique())}
    if primary["low"] > 0:
        verdict = "confirmed" if all(c["low"] > 0 for c in checks.values()) else "confirmed but fragile"
    else:
        verdict = "contradicted" if primary["high"] < 0 else "not confirmed"
    c = s.candidate.to_numpy(bool)
    tc = per_commune(s[c], y[c], unit[c])
    pooled = {k: ap(y, s[k].to_numpy()) for k in METHODS}
    res = {"data": {"communes": int(len(info)), "departments": int(info.dep.nunique()), "universe": len(s), "positives": int(y.sum()),
                    "communes_with_positives": len(t), "candidates": int(c.sum()), "positives_that_are_candidates": int((y & c).sum()),
                    "share_of_positives_in_top5_communes": float(t.positives.nlargest(5).sum() / y.sum())},
           "verdict": verdict, "underpowered_below_40_communes": len(t) < 40, "primary_model_minus_offset": primary, "robustness": checks,
           "mean_within_commune_ap": {k: float(t[k].mean()) for k in METHODS},
           "sd_of_difference": float((t.model - t.offset).std()), "communes_model_better": int((t.model > t.offset).sum()),
           "communes_equal": int((t.model == t.offset).sum()),
           "secondary": {"among_offset_candidates_only": difference(tc, "offset") | {"mean_ap": {k: float(tc[k].mean()) for k in ("model", "offset")},
                                                                                     "base_rate_mean": float((tc.positives / tc.n).mean())},
                         "top20_precision_model_minus_offset": difference(t, "offset", prefix="top20_"),
                         "top20_precision": {k: float(t[f"top20_{k}"].mean()) for k in METHODS},
                         "ap_minus_base_rate": {k: float((t[k] - t.base_rate).mean()) for k in METHODS},
                         "pooled_ap": pooled}}
    for name, m in [("at_least_5_positives", t.positives >= 5), ("rural", t.stratum == "rural"), ("urban", t.stratum == "urban"),
                    ("without_communes_with_a_record_after_the_edition", ~t.insee.isin(late))]:
        if m.sum() > 1:
            g = t[m].reset_index(drop=True)
            res["secondary"][name] = difference(g, "offset") | {"mean_ap": {k: float(g[k].mean()) for k in ("model", "offset")}}
    # Pooled difference: recomputed in each draw from the counts of the drawn communes.
    d = boot_ap(y, s.model.to_numpy(), unit) - boot_ap(y, s.offset.to_numpy(), unit)
    res["secondary"]["pooled_model_minus_offset"] = {"value": pooled["model"] - pooled["offset"], "low": float(np.nanpercentile(d, 2.5)), "high": float(np.nanpercentile(d, 97.5))}
    return res, t


def main():
    only_scores = "--scores" in sys.argv
    t0 = time.time()
    sample = pd.read_csv(HOME / "sample.csv", dtype={"insee": str, "dep": str, "region": str})
    codes = sorted(sample.insee)
    orx.plan([{"phase": "communes", "of": len(codes), "unit": "communes"}, "summary", "figures"])
    run = orx.progress(total=len(codes), unit="communes", phase="communes")
    done = {}
    size = {c: (HOME / "data" / "2023" / f"{c}.npz.xz").stat().st_size for c in codes}
    with ProcessPoolExecutor(WORKERS) as ex:
        jobs = [ex.submit(one, c, not only_scores) for c in sorted(codes, key=lambda c: -size[c])]
        for k, f in enumerate(as_completed(jobs), 1):
            r = f.result()
            done[r[0]] = r[1:]
            run.step(k)
            print(f"{k}/{len(codes)} {r[0]}: universe {len(r[1])}, {time.time() - t0:.0f}s", flush=True)
    s = pd.concat([done[c][0] for c in codes], ignore_index=True)
    assert max(done[c][1] for c in codes) <= LAST_RECORD, "BD TOPO holds a record newer than its edition"
    h = digest(s)
    if only_scores:
        to_json(HOME / "scores.json", {"sha256": h, "rows": len(s), "communes": len(codes), "candidates": int(s.candidate.sum())})
        print("scores hash", h, "rows", len(s))
        return
    assert h == json.loads((HOME / "scores.json").read_text(encoding="utf-8"))["sha256"], "scores differ from those committed before the labels"
    print("scores match the hash committed before the labels")
    run.phase("summary")
    y = np.concatenate([done[c][2] for c in codes]).astype(bool)
    res, t = analyse(s, y, sample, [c for c in codes if done[c][1] > EDITION])
    to_json(HOME / "results.json", res)
    t.to_csv(HOME / "communes.csv", index=False, float_format="%.4f", lineterminator="\n")
    p = res["primary_model_minus_offset"]
    run.step(1, primary=p["value"], low=p["low"], high=p["high"], ap_model=res["mean_within_commune_ap"]["model"], ap_offset=res["mean_within_commune_ap"]["offset"])
    for k, r in {"primary": p, **res["robustness"], "candidates_only": res["secondary"]["among_offset_candidates_only"]}.items():
        run.row("tests", test=k, value=round(r["value"], 4), low=round(r["low"], 4), high=round(r["high"], 4))
    run.phase("figures")
    from figs.confirm import draw
    draw(HOME)
    print(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
