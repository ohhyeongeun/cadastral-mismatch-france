# Analysis plan

Written and committed before any outcome (the 2026 cadastre against the 2023 candidates) was computed.
Results are for France. Nothing here was tested in Korea.

## Question

Can disagreement between a cadastral map and the land as built be found automatically, and does estimating
the local offset between the two maps work better than a fixed tolerance?

## Data and dates

| Role | Source | Edition |
|---|---|---|
| Observed buildings | IGN BD TOPO, archived department edition (not today's WFS) | 2023-03-15 |
| Registered buildings and parcels | Etalab cadastre | 2023-04-01 |
| Later evidence | Etalab cadastre, buildings | 2026-09-01 |

Why not the WFS: it serves only the current state. If IGN re-sources a building once the cadastre registers it, the
current source attribute would leak the outcome. The archived edition was published before the detection date.
Check: no BD TOPO record may carry a creation or modification date after 2023-03-15.

**Circularity.** Many BD TOPO buildings are copied from the cadastre (`ORIGIN_BAT = Cadastre`). They cannot reveal a
missing registration. The share is reported, and candidates are drawn only from buildings of any other origin.
What remains: IGN keeps imagery as the origin mostly where it found no cadastral building, so being in this
universe is itself informative. Every rule is therefore compared with "all buildings of the universe" as a baseline.

## Sample

Seed 20261229. For each of the 12 mainland regions: one department drawn at random among those holding both strata;
in it one rural commune (500-3,000 inhabitants) and one urban commune (8,000-50,000). 24 communes. A commune
whose files are missing in either snapshot is replaced by the next in the seeded order. Corsica, overseas, and
department 90 are excluded; Belfort (90010) is the pilot used to debug the code on 2023 data only.

## Definitions (fixed)

- **Universe U**: BD TOPO 2023 buildings, origin not Cadastre, footprint >= 20 m2, centroid in the commune and more
  than 10 m inside its limit.
- **Offset**: coarse commune shift by voting over centroid differences within 20 m; then mutual nearest centroids within
  8 m after the coarse shift, area ratio within 0.6-1/0.6; the local offset is the median of the 30 nearest pairs within 500 m (at least
  10, else the commune median, else zero). Buildings with planimetric source `BDParcellaire` (copied without
  adjustment) are left out of the pairs, because their offset is zero by construction. A pair never votes for itself.
- **Coverage**: share of the observed footprint covered by registered buildings. *raw*: as is. *buffer*: registered
  buildings grown by 2 m (1, 3 and 5 m as sensitivity). *offset*: observed building moved by the local offset.
- **Missing-registration candidate**: coverage < 0.2.
- **Boundary crossing**: footprint area outside the parcel that holds most of it is >= 5 m2. *raw*, *buffer* (footprint
  shrunk by 2 m), *offset*.
- **Outcome y = 1 (newly registered)**: a building of the 2026 cadastre that is new (less than half of it covered by 2023
  registered buildings grown by 2 m) intersects the observed building by at least 30% of the smaller of the two areas.
  No offset estimate enters this label. y = 0 means *not seen registered by 2026-09-01*, not a false alarm.

## Hypotheses

- **H1 (primary).** Ranking U with the offset-corrected rule gives a higher average precision for y than with the 2 m buffer rule.
  Both rank candidates first, larger footprints first, and non-candidates after, larger first.
  **Primary metric: difference in pooled average precision, offset minus buffer**, 95% interval from 2,000 bootstrap draws of communes.
- **H2.** Offset correction removes a larger share of apparent boundary crossings than of missing-registration candidates.
- **H3.** For matched pairs whose registered building does not cross a parcel line in its own map, the offset rule raises
  fewer false crossings than raw, and at a similar false-alarm level keeps more injected true crossings than the buffer.
- **H4.** A gradient-boosting ranker, tested on departments it never saw (12 folds, so never the same commune), beats the best simple rule
  in average precision.

Secondary: precision, lift over U, precision at the top 10%, share of all newly registered buildings that were candidates
(recall-like; buildings put up after the 2023 observation are counted as missed), results by stratum, a label computed with offset
alignment, thresholds 0.1 and 0.5. Secondary results are descriptive; no multiplicity correction.

The ranker is `HistGradientBoostingClassifier` with fixed settings (200 iterations, learning rate 0.05, 15 leaves, minimum leaf 20,
L2 = 1), no tuning. Its features come only from the two 2023 layers.

## Known-answer tests

1. Shift the registered layer and parcels of every commune by 0, 2, 5 and 10 m in a seeded random direction; report the error of the
   recovered shift and the candidate counts under each rule.
2. Delete a seeded 5% of the registered buildings that match an observed building one to one, and report the share flagged by
   each rule under each shift.
3. Move matched, non-crossing observed buildings across their parcel's nearest edge by 2, 4 and 6 m; report the share flagged.

## Reading the results

An interval that includes zero is reported as no detectable difference. Changes after this commit are listed under
"Deviations" in this file with the reason.

## Deviations

**D1 (before any outcome was computed; found on the pilot, 2023 layers only).** In Belfort the BD TOPO buildings labelled
`BDParcellaire recalée` (cadastre copies that IGN shifted) sit a uniform 1.0 m from the 2023 cadastre, while buildings drawn from imagery
sit at about 0 m. The copies carry IGN's past adjustment, not the present offset of independent observations, and they outnumber the independent ones
about 16 to 1. Therefore:
- only buildings of non-cadastre origin vote for the offset (the plan had excluded only `BDParcellaire`);
- H2, H3 and tests 1-3 use universe U instead of all observed buildings;
- the planned estimator is kept as a sensitivity rule, `copies`, and the gap between the two estimates is reported per commune.

**D2 (pilot outcomes).** While debugging `run.py` after D1, the pilot town's 2026 outcomes were computed in a dry run. The pilot is not in the
sample and no definition was changed.

**D3 (after the first full run).** Definitions, thresholds, rules and model settings are unchanged. Added or repaired:
- the matched false-alarm comparison of H3, which was planned but missing from the first run;
- descriptive extras not in the plan: H1 with each commune left out, how concentrated the positives are, and the share of already observed
  buildings among the later registered ones that were candidates;
- speed: containment shortcut and an exact faster bootstrap (all rule results stayed identical);
- repeatability of the ranker: inputs rounded to 4 decimals and one thread per fold. Its average precision was 0.061 before and is 0.064 now;
  the reading of H4 did not change.
