"""Reproduce every number and figure offline from data/. Usage: uv run --locked python run.py"""
import json
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"  # four processes, one thread each; also makes the model repeatable

import numpy as np
import pandas as pd

from cadint.rank import BOOT, ap, boot_ap, boot_ratio, fit_fold, folds, interval, matched_detection, table
from cadint.study import GROWS, MAX_COVER, MIN_CROSS, PUSHES, RULES, commune

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    import sys
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")
    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *args, **kwargs): return self
        def __enter__(self): return self
        def __exit__(self, *exc): return False
    sys.modules["orx_run"] = _Off()
    import orx_run as orx

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results"
WORKERS = 4


def rule_score(cover, area, limit=MAX_COVER):
    """Candidates first, larger first; then the rest, larger first."""
    return np.where(cover < limit, 1e7, 0.0) + np.minimum(area, 9e6)


def measure(name, score, y, unit, chosen=None):
    """Average precision with interval, and (for a rule with a candidate list) its precision."""
    r = {"ap": interval(ap(y, score), boot_ap(y, score, unit))}
    top = np.argsort(-score, kind="stable")[: max(1, round(0.1 * len(y)))]
    r["precision_top10pct"] = float(y[top].mean())
    if chosen is not None:
        r |= {"candidates": int(chosen.sum()), "precision": interval(y[chosen].mean(), boot_ratio(y & chosen, chosen, unit)),
              "positives_kept": int(chosen[y].sum()), "share_of_positives_kept": float(chosen[y].mean())}
    return r


def compare(a, b, y, unit):
    return interval(ap(y, a) - ap(y, b), boot_ap(y, a, unit) - boot_ap(y, b, unit))


def rank_all(d, y, unit, model=None):
    area = d.area.to_numpy()
    s = {"area_only": area} | {r: rule_score(d[f"cover_{r}"].to_numpy(), area) for r in RULES}
    if model is not None:
        s["model"] = model
    out = {k: measure(k, v, y, unit, d[f"cover_{k}"].to_numpy() < MAX_COVER if k in RULES else None) for k, v in s.items()}
    out["base_rate"] = interval(y.mean(), boot_ratio(y, np.ones(len(y), bool), unit))
    for k in s:
        out[k]["lift"] = out[k]["ap"]["value"] / y.mean()
    return out, s


def main():
    t0 = time.time()
    paths = sorted((ROOT / "data" / "communes").glob("*.npz.xz"))
    sample = pd.read_csv(ROOT / "data" / "sample.csv", dtype={"insee": str, "dep": str, "region": str})
    assert [p.name.split(".")[0] for p in paths] == sorted(sample.insee), "data/communes does not match data/sample.csv"
    deps = sorted(sample.dep.unique())
    orx.plan([{"phase": "communes", "of": len(paths), "unit": "communes"},
              {"phase": "ranker", "of": len(deps), "unit": "folds"}, "summary", "figures"])
    run = orx.progress(total=len(paths), unit="communes", phase="communes")
    done = []
    ex = ProcessPoolExecutor(WORKERS)
    # Largest first, so that one big commune does not finish alone at the end.
    jobs = [ex.submit(commune, p) for p in sorted(paths, key=lambda p: -p.stat().st_size)]
    for n, f in enumerate(as_completed(jobs), 1):
        r = f.result()
        done.append(r)
        i = r["info"]
        run.row("communes", insee=i["insee"], universe=i["universe"], registered_later=i["positives"], offset_m=round(i["offset_median"], 2))
        run.step(n)
        print(f"{i['insee']}: universe {i['universe']}, positives {i['positives']}, offset {i['offset_median']:.2f} m, {time.time() - t0:.0f}s", flush=True)
    done.sort(key=lambda r: r["info"]["insee"])
    info = pd.DataFrame([r["info"] for r in done]).merge(sample[["insee", "stratum", "dep", "region", "population"]], on="insee")
    known = pd.DataFrame([k for r in done for k in r["known"]])
    push = pd.DataFrame([k for r in done for k in r["push"]])
    d = pd.concat([r["rows"] for r in done], ignore_index=True).merge(sample[["insee", "stratum", "dep"]], on="insee")
    assert info.latest_record.max() <= "2023-03-15", "BD TOPO holds a record newer than its edition"

    y, unit = d.y.to_numpy(bool), d.insee.to_numpy()
    with run.phase("ranker", total=len(deps), unit="folds") as p:
        x, model = table(d), np.full(len(d), np.nan)
        for k, f in enumerate(as_completed([ex.submit(fit_fold, x, y, *s) for s in folds(d.dep)]), 1):
            test, score = f.result()
            model[test] = score
            p.step(k)
    ex.shutdown()
    assert np.isfinite(model).all()

    run.phase("summary")
    ranking, s = rank_all(d, y, unit, model)
    simple = max(("area_only",) + RULES, key=lambda k: ranking[k]["ap"]["value"])
    res = {"data": {"communes": len(info), "departments": len(deps), "observed": int(info.observed.sum()),
                    "registered_2023": int(info.registered.sum()), "registered_2026": int(info.later.sum()), "parcels": int(info.parcels.sum()),
                    "universe": len(d), "positives": int(y.sum()), "communes_without_positives": int((info.positives == 0).sum()),
                    "share_of_positives_in_top5_communes": float(info.positives.nlargest(5).sum() / y.sum()), "latest_bdtopo_record": info.latest_record.max(),
                    "copied_share_median": float(info.copied_share.median()), "copied_share_min": float(info.copied_share.min()),
                    "copied_share_max": float(info.copied_share.max())},
           "offset": {"median_of_commune_medians_m": float(info.offset_median.median()), "max_commune_median_m": float(info.offset_median.max()),
                      "min_commune_median_m": float(info.offset_median.min()), "communes_over_1m": int((info.offset_median > 1).sum()),
                      "residual_before_m": float(info.residual_before.median()), "residual_after_m": float(info.residual_after.median()),
                      "cadastre_moved_2023_2026_max_m": float(info.cadastre_moved.max()),
                      "planned_vs_used_median_m": float(info.planned_vs_used_m.median()), "planned_vs_used_max_m": float(info.planned_vs_used_m.max())},
           "ranking": ranking,
           "h1_offset_minus_buffer_ap": compare(s["offset"], s["buffer"], y, unit),
           "offset_minus_raw_ap": compare(s["offset"], s["raw"], y, unit),
           "offset_minus_area_ap": compare(s["offset"], s["area_only"], y, unit),
           "h4_best_simple_rule": simple, "h4_model_minus_best_simple_ap": compare(s["model"], s[simple], y, unit)}

    # H2: how much each correction removes, for the two kinds of disagreement.
    cu = info.insee.to_numpy()
    removed = lambda raw, new: interval(1 - new.sum() / raw.sum(), 1 - boot_ratio(new.to_numpy(), raw.to_numpy(), cu))
    cand = {r: d.assign(c=d[f"cover_{r}"] < MAX_COVER).groupby("insee").c.sum().reindex(info.insee).reset_index(drop=True) for r in RULES}
    h2 = {"missing": {r: int(cand[r].sum()) for r in RULES}, "crossing": {r: int(info[f"cross_{r}"].sum()) for r in RULES}}
    for r in ("buffer", "offset"):
        h2[f"missing_removed_{r}"] = removed(cand["raw"], cand[r])
        h2[f"crossing_removed_{r}"] = removed(info.cross_raw, info[f"cross_{r}"])
    a = 1 - boot_ratio(info.cross_offset.to_numpy(), info.cross_raw.to_numpy(), cu)
    b = 1 - boot_ratio(cand["offset"].to_numpy(), cand["raw"].to_numpy(), cu)
    h2["difference_crossing_minus_missing_offset"] = interval(h2["crossing_removed_offset"]["value"] - h2["missing_removed_offset"]["value"], a - b)
    res["h2"] = h2
    # H3: false alarms on pairs that do not cross in the registered map, and detection of pushed buildings.
    n = info.cross_clean_n.to_numpy()
    res["h3"] = {"pairs": int(n.sum())} | {f"false_crossing_{r}": interval(info[f"cross_clean_{r}"].sum() / n.sum(),
                                           boot_ratio(info[f"cross_clean_{r}"].to_numpy(), n, cu)) for r in RULES}
    res["h3"]["detected_after_push"] = {str(m): {r: interval(g[r].sum() / g.n.sum(), boot_ratio(g[r].to_numpy(), g.n.to_numpy(), g.insee.to_numpy())) for r in RULES}
                                        for m, g in push.groupby("push")}
    fa = lambda r: boot_ratio(info[f"cross_clean_{r}"].to_numpy(), n, cu)
    res["h3"]["false_crossing_offset_minus_raw"] = interval((info.cross_clean_offset.sum() - info.cross_clean_raw.sum()) / n.sum(), fa("offset") - fa("raw"))
    stack = lambda part: {r: np.concatenate([part(q)[r] for q in done if part(q)]) for r in RULES}
    names = lambda part: np.concatenate([np.full(len(part(q)["raw"]), q["info"]["insee"]) for q in done if part(q)])
    clean = lambda q: q["clean_m2"]
    res["h3"]["at_the_false_alarm_rate_of_the_buffer"] = matched = {}
    for m in PUSHES:
        far = lambda q: q["pushed_m2"].get(m)
        matched[str(m)] = {}
        for r in ("raw", "offset"):
            dif, hit, thr = matched_detection(stack(clean), stack(far), r, "buffer", MIN_CROSS, names(clean), names(far))
            matched[str(m)][r] = {"threshold_m2": float(thr[0]), "detected": interval(hit[0], hit[1:]), "minus_buffer": interval(dif[0], dif[1:])}
    res["known_answer"] = {str(m): {"median_error_m": float(g.error_median.median()), "communes_with_error_over_half_a_metre": int((g.error_median > 0.5).sum()), "worst_commune_median_error_m": float(g.error_median.max()),
                                    "p95_error_m_median": float(g.error_p95.median()), "deleted": int(g.deleted.sum()),
                                    "candidates": {r: int(g[f"cand_{r}"].sum()) for r in RULES},
                                    "deleted_found": {r: interval(g[f"found_{r}"].sum() / g.deleted.sum(), boot_ratio(g[f"found_{r}"].to_numpy(), g.deleted.to_numpy(), g.insee.to_numpy())) for r in RULES}}
                           for m, g in known.groupby("shift")}
    tot = int(info.new_later.sum())
    res["recall_like"] = {"new_later_buildings": tot, "new_later_created_after_t0": int(info.new_by_date.sum())} | {
        k: interval(info[c].sum() / tot, boot_ratio(info[c].to_numpy(), info.new_later.to_numpy(), cu))
        for k, c in [("overlap_any_2023_observed", "seen_any"), ("overlap_universe", "seen_universe")] + [(f"overlap_{r}_candidate", f"seen_{r}") for r in RULES]}
    res["recall_like"]["offset_candidate_given_observed_2023"] = interval(info.seen_offset.sum() / info.seen_any.sum(), boot_ratio(info.seen_offset.to_numpy(), info.seen_any.to_numpy(), cu))
    # Sensitivity (descriptive).
    area = d.area.to_numpy()
    y2 = d.y_aligned.to_numpy(bool)
    sens = {"label_after_alignment": {"positives": int(y2.sum()), "offset_minus_buffer_ap": compare(s["offset"], s["buffer"], y2, unit),
                                      "ap": {k: ap(y2, v) for k, v in s.items()}}}
    sc = rule_score(d.cover_copies.to_numpy(), area)
    sens["planned_estimator_with_copies"] = {"candidates": int((d.cover_copies < MAX_COVER).sum()), "ap": ap(y, sc), "used_minus_planned_ap": compare(s["offset"], sc, y, unit)}
    for lim in (0.1, 0.5):
        so, sb = (rule_score(d[f"cover_{r}"].to_numpy(), area, lim) for r in ("offset", "buffer"))
        sens[f"cover_limit_{lim}"] = compare(so, sb, y, unit)
    for g in GROWS:
        col = "cover_buffer" if g == 2 else f"cover_buffer{g:g}"
        c = d[col].to_numpy() < MAX_COVER
        sens[f"buffer_{g:g}m"] = {"candidates": int(c.sum()), "precision": float(y[c].mean()), "share_of_positives_kept": float(c[y].mean()),
                                  "offset_minus_this_ap": compare(s["offset"], rule_score(d[col].to_numpy(), area), y, unit)}
    for st in ("rural", "urban"):
        m = (d.stratum == st).to_numpy()
        sens[f"stratum_{st}"] = {"universe": int(m.sum()), "positives": int(y[m].sum()), "base_rate": float(y[m].mean()),
                                 "ap": {k: ap(y[m], v[m]) for k, v in s.items()}, "offset_minus_buffer_ap": compare(s["offset"][m], s["buffer"][m], y[m], unit[m])}
    per = pd.DataFrame([{"insee": c, "n": int(m.sum()), "positives": int(y[m].sum())} | {k: ap(y[m], v[m]) if y[m].any() else np.nan for k, v in s.items()}
                        for c in np.unique(unit) for m in [unit == c]])
    sens["mean_of_commune_ap"] = {"communes_with_positives": int((per.positives > 0).sum())} | {k: float(per[k].mean()) for k in s}
    drop = [ap(y[unit != c], s["offset"][unit != c]) - ap(y[unit != c], s["buffer"][unit != c]) for c in np.unique(unit)]
    sens["h1_leave_one_commune_out"] = {"lowest": min(drop), "highest": max(drop)}
    res["sensitivity"] = sens
    res["settings"] = {"bootstrap_draws": BOOT, "bootstrap_unit": "commune", "interval": "95% percentile"}

    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    csv = dict(index=False, float_format="%.4f", lineterminator="\n")
    info.merge(per.drop(columns=["n", "positives"]).add_prefix("ap_").rename(columns={"ap_insee": "insee"}), on="insee", how="left").to_csv(OUT / "communes.csv", **csv)
    known.to_csv(OUT / "known_answer.csv", **csv)
    push.to_csv(OUT / "push.csv", **csv)
    run.step(1, ap_offset=ranking["offset"]["ap"]["value"], ap_buffer=ranking["buffer"]["ap"]["value"], ap_model=ranking["model"]["ap"]["value"],
             h1=res["h1_offset_minus_buffer_ap"]["value"], crossing_removed=h2["crossing_removed_offset"]["value"])
    for k in ("area_only",) + RULES + ("model",):
        run.row("ranking", rule=k, ap=round(ranking[k]["ap"]["value"], 4), lift=round(ranking[k]["lift"], 3), top10=round(ranking[k]["precision_top10pct"], 4))
    run.phase("figures")
    from figs.make import draw
    draw(OUT, ROOT / "figs")
    print(json.dumps({k: res[k] for k in ("data", "offset", "ranking", "h1_offset_minus_buffer_ap", "h4_model_minus_best_simple_ap", "h2", "h3")}, indent=1, ensure_ascii=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
