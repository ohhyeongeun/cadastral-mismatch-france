"""Check every number in main.tex against the result files. Needs only Python: python paper/check_numbers.py

1. Each \\res{key}{value} and \\ci{key}{value}{low}{high} must equal the rounded value in the JSON file.
2. No other digit may appear in the text, except the design constants listed below, each as an exact phrase.
"""
import csv
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
FILES = {"r": "results/results.json", "c": "confirm/results.json", "e": "confirm/explore.json", "y": "confirm/explore_year.json"}
DATA = {k: json.loads((HERE.parent / f).read_text(encoding="utf-8")) for k, f in FILES.items()}
R, C = DATA["r"], DATA["c"]
with open(HERE.parent / "results/communes.csv", encoding="utf-8") as _f:
    OVER_1M = sum(int(float(r["positives"])) for r in csv.DictReader(_f) if float(r["offset_median"]) > 1)
DERIVED = {"recovered": R["data"]["communes"] - R["known_answer"]["5"]["communes_with_error_over_half_a_metre"],
           "covered_share": 100 * (1 - R["ranking"]["raw"]["candidates"] / R["data"]["universe"]),
           "over_1m_positives": OVER_1M,
           **{"top20_" + k: 100 * C["secondary"]["top20_precision"][k] * C["data"]["communes_with_positives"] / C["data"]["communes"] for k in ("model", "offset")},
           "model_worse": C["data"]["communes_with_positives"] - C["communes_model_better"] - C["communes_equal"]}

# Not results: definitions and settings from PLAN.md and PLAN-2.md, dates, and one figure quoted from a cited paper.
CONSTANTS = [
    r"2\,m tolerance", r"2\,m buffer", r"grown by 2\,m", r"2023 map by 2\,m", r"95\% interval", r"95\% percentile intervals", "15 March 2023", "1 April 2023", "1 September 2026",
    "September 2026", r"footprint of at least 20\,m$^2$", r"more than 10\,m inside", r"less than 20\% of its footprint", "30 nearest pairs",
    r"at least 30\% of the smaller", "Its 20 inputs", "12 mainland regions", "2,000 bootstrap draws", "10,000 bootstrap draws", r"at 10\% and", r"at 50\%.",
    r"artificially by 5\,m", r"At 10\,m, candidates", r"at least 5\,m$^2$ beyond", r"pushed 4\,m across", r"at 2 and 6\,m", r"above 1\,m", r"at least 20\% covered", "split at 2020", "at least 60 new registered buildings",
    "5 or more positives", "top 20 buildings", "aimed at 80 communes", "of the 20 drawn departments", r"by 50\,cm", r"precision of 6.93\%",
    "recorded in 2020 or later", "recorded by 2009", "for 2010--2014", "for 2015--2019", "recorded before 2020", "top 20 per commune",
    "H1", "H2", "H3", "H4", "(1)", "(2)", "(3)", "2023", "2026"]


def lookup(key):
    key, _, scale = key.partition("*")
    source, path = key.split(":", 1)
    if source == "d":
        return DERIVED[path]
    v = DATA[source]
    for p in path.split("/"):
        v = v[p]
    return v * float(scale) if scale and not isinstance(v, dict) else v


def differs(value, shown):
    plain = shown.replace("{,}", "")
    decimals = len(plain.partition(".")[2])
    return f"{value:.{decimals}f}" != plain


def main():
    text = (HERE / "main.tex").read_text(encoding="utf-8")
    text = text.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    arg = r"\{((?:[^{}]|\{,\})*)\}"
    bad, n = [], 0
    for key, *shown in re.findall(r"\\ci" + arg * 4, text):
        for part, s in zip(("value", "low", "high"), shown):
            n += 1
            if differs(lookup(key)[part], s):
                bad.append(f"{key}/{part}: text {s}, file {lookup(key)[part]}")
    for key, s in re.findall(r"\\res" + arg * 2, text):
        n += 1
        if differs(lookup(key), s):
            bad.append(f"{key}: text {s}, file {lookup(key)}")
    rest = re.sub(r"\\ci" + arg * 4 + r"|\\res" + arg * 2, " ", text)
    rest = re.sub(r"\\(?:citet|citep|ref|label|includegraphics(?:\[[^\]]*\])?|url|fbox\{\\parbox)\{[^}]*\}|\\itemsep\d+pt", " ", rest)
    rest = re.sub(r"\s+", " ", rest)
    for phrase in CONSTANTS:  # longer phrases are listed before the bare years
        if phrase not in rest:
            bad.append(f"listed constant not in the text: {phrase}")
        rest = rest.replace(phrase, " ")
    bad += [f"unlisted number: ...{rest[max(0, m.start() - 40):m.end() + 25]}..." for m in re.finditer(r"\d+", rest)]
    print("\n".join(bad) or f"{n} values match the result files; no unlisted number in the text")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
