"""The numbers quoted in README.md are those in results/results.json."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_readme_matches_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    r = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    num = lambda v, d=3: f"{v:.{d}f}".replace("-", "−")
    ci = lambda x, d=3, s=1: f"{num(s * x['value'], d)} ({num(s * x['low'], d)} ~ {num(s * x['high'], d)})"
    pct = lambda v, d=1: f"{num(100 * v, d)}%"
    pci = lambda x, d=1: f"{pct(x['value'], d)}({num(100 * x['low'], d)} ~ {pct(x['high'], d)})"
    d, k, h2, h3, ka, o, rec = (r[x] for x in ("data", "ranking", "h2", "h3", "known_answer", "offset", "recall_like"))
    want = [f"{d[x]:,}" for x in ("observed", "registered_2023", "parcels", "universe", "positives")]
    want += [d["latest_bdtopo_record"], pct(d["copied_share_median"], 0), pct(d["share_of_positives_in_top5_communes"], 0), f"{d['communes_without_positives']}곳"]
    want += [ci(k[x]["ap"]) for x in ("area_only", "raw", "buffer", "offset", "model")]
    want += [f"| {k[x]['candidates']:,} | {pct(k[x]['precision']['value'])} | {k[x]['positives_kept']} |" for x in ("raw", "buffer", "offset")]
    want += [pci(k["offset"]["precision"]), pct(k["base_rate"]["value"]), f"{k['raw']['candidates'] - k['buffer']['candidates']}개"]
    h1, h4 = r["h1_offset_minus_buffer_ap"], r["h4_model_minus_best_simple_ap"]
    want += [f"{num(h1['value'])}(95% 구간 {num(h1['low'])} ~ {num(h1['high'])})", f"{num(h4['value'])}({num(h4['low'])} ~ {num(h4['high'])})"]
    want += [f"중앙값 {o['median_of_commune_medians_m']:.1f} m", f"보정 전 {o['residual_before_m']:.1f} m, 보정 후 {o['residual_after_m']:.1f} m"]
    want += [pci(h2["crossing_removed_offset"]), pci(h2["missing_removed_offset"]), f"{h3['pairs']:,}쌍"]
    want += [f"보정 없이 {pct(h3['false_crossing_raw']['value'])}, 위치 보정 {pct(h3['false_crossing_offset']['value'])}, 2 m 허용오차 {pct(h3['false_crossing_buffer']['value'])}"]
    want += [f"{-100 * h3['false_crossing_offset_minus_raw']['value']:.1f}%p"]
    m4 = h3["at_the_false_alarm_rate_of_the_buffer"]["4"]["offset"]["detected"]["value"]
    want += [f"허용오차 방식은 {pct(h3['detected_after_push']['4']['buffer']['value'], 0)}, 위치 보정은 {pct(m4, 0)}"]
    f = ka["0"]["deleted_found"]
    want += [f"위치 보정이 {pct(f['offset']['value'], 0)}, 2 m 허용오차가 {pct(f['buffer']['value'], 0)}", f"{ka['0']['deleted']}동"]
    want += [f"{ka[s]['candidates'][x]:,}개" for s in ("0", "10") for x in ("raw", "offset")]
    want += [f"{rec['new_later_buildings']:,}동", pct(rec["overlap_any_2023_observed"]["value"], 0)]
    g = rec["offset_candidate_given_observed_2023"]
    want += [f"{pct(g['value'], 0)}({num(100 * g['low'], 0)} ~ {pct(g['high'], 0)})", f"{24 - ka['5']['communes_with_error_over_half_a_metre']}곳"]
    assert [w for w in want if w not in text] == []
