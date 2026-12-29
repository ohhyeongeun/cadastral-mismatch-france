# PLAN-2: does the ranker beat simple rules within communes?

A confirmatory study, committed before any new commune was screened, downloaded or scored. Results will concern France, not Korea.

## Why

In the published study, mean within-commune average precision (AP) was 0.389 for gradient boosting and 0.308, 0.307 and 0.299 for the
offset, uncorrected and 2 m buffer rules (12 communes with positives; 0.150 for area alone). This was noticed after the results. Pooled AP pointed the other way.
The 12 paired differences, recomputed from `results/communes.csv`:

| Model minus | Mean | SD | 95% bootstrap interval | Communes where the model wins |
|---|---|---|---|---|
| offset rule | 0.080 | 0.210 | -0.028 to 0.194 | 7 of 12 |
| no correction | 0.082 | 0.208 | -0.026 to 0.195 | 7 of 12 |
| 2 m buffer | 0.090 | 0.172 | -0.005 to 0.182 | 8 of 12 |

So the lead is unproven. Five of the 12 communes have only one or two positives, where AP is mostly luck.
Because the metric was picked after seeing the results, the true gain is probably smaller than 0.08.

## Hypothesis and decision

**H1.** On new communes, the frozen model has a higher mean within-commune AP than the frozen best simple rule.

- **Primary metric:** mean over communes with at least one positive of AP(model) - AP(offset rule).
  The offset rule is the comparator because it had the highest within-commune mean of the simple rules on the 24 old communes. It is fixed now, not re-picked on new data.
- **Interval:** 95% percentile bootstrap over communes, 10,000 draws.
- **Confirmed** if the interval lies above 0. **Not confirmed** if it includes 0. **Contradicted** if it lies below 0.
- **Required robustness checks:** the same difference against each of the other three rules, against the best of the four re-picked in every draw
  (the hardest comparator), and with a bootstrap over departments. If any of these intervals includes 0, a confirmed result is reported as fragile.
- **Secondary, descriptive:** communes with at least 5 positives; pooled AP; precision in the top 20 per commune; rural and urban; AP minus commune base rate.

## What is frozen

- Rules, thresholds, universe, offset estimator and label: as in commit `3d60674`. Editions: BD TOPO 2023-03-15, cadastre 2023-04-01 and 2026-09-01.
- Model: same settings and 20 inputs, fitted once on all 24 old communes (10,708 buildings, 270 positives). The published figures are out-of-fold, so this
  final fit does not exist yet. It is made first, from the committed data. Its file hash and its predictions on a fixed test table are committed before any new download.
- **Code change needed:** the published code numbers the text categories (use, nature, source) from the data at hand, so new communes would silently change the codes. The category
  lists will be stored with the model; an unseen category is treated as missing.
- No refit, tuning or threshold change on new communes. The 24 old communes, Belfort and their 13 departments are excluded, so every department is new to the model.

## Finding communes with positives without bias

Half of the old communes had no positives, so a plain random sample would waste about half the communes.
Screen on the cadastre alone: one department-wide building file per edition (about 18 MB each for Indre, the one checked) covers every commune.

1. Count, per commune, 2026 buildings of at least 20 m2 that are new under the published geometric definition. No observed building, candidate, rule or score is read.
2. Eligible: population 500-3,000 or 8,000-50,000 (the published strata) and **at least 60 new buildings**.
3. Exclude communes whose cadastre moved by more than 0.5 m between editions (redrawn maps create false "new" buildings).
4. In a seeded order, take up to 2 rural and 2 urban communes per department; fill gaps from the other stratum.

The threshold was set on the old communes: 7 of 24 passed, and all 7 had positives (120, 58, 33, 27, 9, 6 and 1).

**What this does and does not bias.** The screen uses the later cadastre, so it is related to the label. It never sees the observed layer or any ranking, and all methods are
compared on the same buildings, so it is not steered towards the model or a rule. It does change the population: conclusions hold for *communes with active cadastral updating*, and base
rates and precision will not represent France. Communes are never chosen by their number of positives. The list is committed before any BD TOPO download.

## Number of communes

The SD of the difference is 0.21 over all 12 communes and 0.13 over the 7 that pass the screen. Each range below uses these two values.

| Communes with positives | Half-width of the 95% interval | Smallest true gain found with 80% power |
|---|---|---|
| 30 | 0.048-0.075 | 0.068-0.107 |
| 50 | 0.037-0.058 | 0.053-0.083 |
| **70** | **0.031-0.049** | **0.045-0.070** |

**Target: 80 communes, 4 in each of 20 departments, expecting about 70 with positives** (a judgement from the 7 of 7 above, not a measured rate). If communes of one department resemble
each other (correlation 0.2, an assumption), half-widths grow by about a quarter.

The 20 departments are drawn with a seed: one in each of the 12 mainland regions, the other 8 at random. A department without 4 eligible communes keeps those it has. The size is fixed: no extension after seeing
scores. With fewer than 40 communes with positives, the result is called underpowered. A gain below about 0.04 will not be reliably detected.

## Cost

| Item | Estimate | Basis |
|---|---|---|
| BD TOPO per department | mean 185 MB, median 179, range 77-312 | sizes of the 81 unused mainland departments, read from the server |
| BD TOPO, 20 departments | about 3.7 GB | same |
| Screening files | about 0.7-1.2 GB | 2 files per department; only one department checked |
| Download and extraction | about 5.5 min per archive, 2 h in all, plus about 20 min for screening | last study, 4 connections at about 1 MB/s |
| Build and scoring | about 10-20 min with 2 processes | last study: 24 communes in 2 min with 4 processes, including injection tests not repeated here |
| Peak disk | plan for 2 GB; kept data about 40-60 MB | one archive at a time; extracted size not measured before |

- **Disk:** about 16 GB was free at the last check, not 20. Stop if free space falls below 6 GB. Process one archive, then delete that archive and its extracted folder. Only files this
  study downloaded are deleted, by exact path.
- **RAM:** at 2 GB free, use 1 process for extraction and 2 for scoring. Read the department-wide cadastre files line by line (one building per line), never whole. Peak memory was not
  measured before: measure it on the first archive and stop if free memory falls below 700 MB.
- Resume from cache after interruption; at most 4 connections; generic user agent; no personal data in requests.
- Start only after the parent chat says that its measurements are finished.

## Order of work

1. Freeze the model, categories and code; test; commit with this plan.
2. Screen; commit the list of 80 communes and all counts.
3. Download, cut and delete one department at a time. Report only sizes and counts.
4. Compute scores for all methods and commit their hash, then compute labels and the primary metric once.
5. Report whatever comes out. Later changes go into a deviations section.

## Known limits

- Same country, dates and source as before: this tests new places, not new times or another country.
- AP in communes with 1-4 positives stays noisy, which is why the analysis with at least 5 positives is reported next to the primary one.
- The model uses BD TOPO's origin and source fields, which other countries' data may lack.
- "Not registered by 2026" is still not "false".

## Could Korean data support a partial test?

**Not a test of the ranker or of later registration.** I found no Korean registered-building layer in two dated editions that can be downloaded without a login. What exists:

| Source | Role | Access |
|---|---|---|
| [East Asian buildings](https://zenodo.org/records/8174931) (CC BY 4.0) | Observed buildings, South Korea included | Open. The zip is 23 GB, but the server accepts byte ranges, so the South Korean part (about 280 MB compressed, 690 MB unpacked) can be fetched alone |
| [OpenStreetMap yearly extracts](https://download.geofabrik.de/asia/south-korea.html) | Dated observed buildings | Open; coverage and origin of Korean buildings not checked |
| [Gwacheon city buildings](https://www.data.go.kr/data/15129904/fileData.do) (SHP, EPSG:5186, 2026-06-25) | Buildings and walls; apparently a topographic layer, not a register | Listed as free without use restrictions; anonymous download not tested; one edition seen |
| [National cadastral map](https://www.data.go.kr/data/15125044/fileData.do), [integrated building layer](https://www.data.go.kr/data/15083092/fileData.do), [Ulsan Nam-gu cadastral map](https://www.data.go.kr/data/15172186/fileData.do) | Parcels and registered buildings | The portal pages link to VWorld, whose download page contains a "use after login" notice; the download itself was not tried |

The most that could be done today is an engineering check in Gwacheon: run the matching code on Korean coordinates and compare two building layers. It would not test missing registration, parcel crossing or
the ranker, so it is left out of this study.

If the user downloads two dated editions of the integrated building layer with their own VWorld account, the simple rules and the label could run on them. The frozen model could not transfer as it is, because its BD TOPO fields
do not exist there.

## Added at approval, before any new data

- **Candidate lift is not evidence of skill.** A positive is a new registered building less than half covered in 2023, so nearly every positive is a candidate by definition.
  The higher rate of later registration among candidates, reported in the published study, is therefore mostly mechanical. The fair question is ranking within communes, among candidates.
- **Extra secondary metric, descriptive:** the same model-minus-offset-rule AP difference computed among offset-rule candidates only (coverage below 0.2). There, the offset rule is simply "larger first".
- **Details the plan left open.** Seed 20261230. Departments are drawn among those with at least 2 communes in each population band. New buildings are counted for the whole commune. Precision in the top 20
  uses all buildings when a commune has fewer than 20. One process is used throughout while memory is short.

## Deviations

Logged before any building data of the new communes was downloaded:

- **D1. 69 communes, not 80.** The draw of 20 departments was kept and no department was added. In 04 and 78 no commune was eligible (few updates, or the whole cadastre had moved by more than 0.5 m); 80 gave 1;
  the other 17 gave 4 each. This is still above the 40 communes the plan needs.
- **D2. Screening code.** The department files hold every feature on one line, so they are now decoded in pieces, and buildings with identical geometry in both editions are skipped when counting new ones. On 6 old communes
  the counts and the measured shifts were identical to the slower code. No definition changed. Screening took over an hour instead of the 20 minutes estimated.

Logged after the downloads, before any score was saved or any label computed:

- **D3. Date check relaxed by one day.** The check that no BD TOPO record is newer than 2023-03-15 failed. 106 records in 5 communes (46015, 46102, 56115, 56172, 85226; 19 of them in the universe) are dated 2023-03-16, the day after the
  edition's nominal date, and none is later. The files are the archived edition, and the date is still before the 2023 cadastre (2023-04-01), so no outcome can leak. The limit is now 2023-03-16 and no record is dropped.
  A descriptive check without these communes is added.
- **D4. Build ran beside the downloads,** as a second process, because enough memory was free.

Logged after the result:

- **D5. Unplanned analysis.** `explore.py` compares the model with four other one-line rules and shuffles groups of inputs. The four rules were written down before they were scored, but after the primary result was seen,
  so it is exploratory. All four are reported. It changes nothing in the primary analysis.
