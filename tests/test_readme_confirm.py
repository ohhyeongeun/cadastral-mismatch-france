"""The confirmation numbers quoted in README.md are those in confirm/results.json and confirm/explore.json."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_readme_matches_confirmation():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    r, e = (json.loads((ROOT / "confirm" / f"{k}.json").read_text(encoding="utf-8")) for k in ("results", "explore"))
    num = lambda v, d=3: f"{v:.{d}f}".replace("-", "−")
    ci = lambda x: f"{num(x['value'])} ({num(x['low'])} ~ {num(x['high'])})"
    long = lambda x: f"{num(x['value'])}(95% 구간 {num(x['low'])} ~ {num(x['high'])})"
    d, m, q, s = r["data"], r["mean_within_commune_ap"], r["robustness"], r["secondary"]
    assert r["verdict"] == "confirmed"
    want = [f"새 코뮌 {d['communes']}곳(데파르트망 {d['departments']}곳", f"{d['universe']:,}동", f"정답은 {d['positives']:,}개", f"정답이 있는 코뮌은 {d['communes_with_positives']}곳"]
    want += [f"모형 {num(m['model'])}, 위치 보정 규칙 {num(m['offset'])}", f"{d['communes_with_positives']}곳 중 {r['communes_model_better']}곳"]
    want += [f"{d['positives']:,}개 중 {d['positives_that_are_candidates']:,}개"]
    p = r["primary_model_minus_offset"]
    want += [f"| **{ci(p)}** |", f"difference {num(p['value'])}, 95% interval {num(p['low'])} to {num(p['high'])}", f"{num(p['value'])}({num(p['low'])} ~ {num(p['high'])})"]
    want += [f"| {name} | {ci(x)} |" for name, x in {
        "보정 없음과 비교": q["against_raw"], "2 m 허용오차와 비교": q["against_buffer"], "면적순과 비교": q["against_area_only"],
        "네 규칙 중 가장 좋은 것과 비교(매번 다시 고름)": q["against_best_of_four_repicked"], "데파르트망 단위로 다시 뽑기": q["bootstrap_over_departments"],
        "후보들 사이에서만": s["among_offset_candidates_only"], "정답 5개 이상인 코뮌만": s["at_least_5_positives"], "농촌": s["rural"], "도시": s["urban"],
        "기록 날짜가 하루 늦은 5곳을 뺀 경우": s["without_communes_with_a_record_after_the_edition"]}.items()]
    top, all_communes = s["top20_precision"], d["communes_with_positives"] / d["communes"]
    want += [f"모형 {100 * top['model']:.0f}%, 규칙 {100 * top['offset']:.0f}%"]
    want += [f"모형 {100 * top['model'] * all_communes:.0f}%, 위치 보정 규칙 {100 * top['offset'] * all_communes:.0f}%"]
    names = {"newest_first": "최근에 기록된 건물 먼저", "least_covered_first": "등록 건물과 덜 겹치는 건물 먼저",
             "durable_then_larger": "튼튼한 건물(가건물·온실 제외) 먼저, 그다음 큰 건물", "durable_then_newest": "튼튼한 건물 먼저, 그다음 최근 기록"}
    want += [f"| {n} | {num(e['model_minus_rule'][k]['mean_ap_of_rule'])} | {ci(e['model_minus_rule'][k])} |" for k, n in names.items()]
    want += [long(e["model_minus_rule"]["durable_then_newest"]), long(e["old_communes_rule_minus_offset_rule"]["durable_then_newest"])]
    yr = json.loads((ROOT / "confirm" / "explore_year.json").read_text(encoding="utf-8"))
    bands = {"up_to_2009": "2009년까지", "2010_2014": "2010~2014년", "2015_2019": "2015~2019년", "2020_or_later": "2020년 이후"}
    want += [f"| {n} | {yr['by_year'][k]['candidates']:,} | {100 * yr['by_year'][k]['share']:.0f}% |" for k, n in bands.items()]
    want += [ci(yr["ranker_minus_rule"][k]["offset"]) for k in ("before_2020", "2020_or_later")]
    want += [ci(yr["ranker_minus_rule"][k]["durable_then_newest"]).replace(" (", "(") for k in ("before_2020", "2020_or_later")]
    want += [f"상위 20동의 {100 * yr['share_recorded_2020_or_later']['ranker_top_20']:.0f}%", f"후보 전체에서는 {100 * yr['share_recorded_2020_or_later']['all_candidates']:.0f}%"]
    assert [w for w in want if w not in text] == []
