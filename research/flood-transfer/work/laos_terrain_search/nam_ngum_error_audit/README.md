# Model A error audit in Nam Ngum, Laos

Model A caught 135 of 194 flood points and missed 59 at the fixed India cutoff of 0.24. This audit compared drainage and terrain across all 388 published points, then checked radar evidence for 15 stratified misses and 15 distinct non-flood inventory points. The latter minimized geographic separation to the misses. Median separation was 13.4 km, and only two were within 5 km. The inventory's non-flood points tend to be on steep slopes and ridges, so these controls provide limited evidence about nearby, similar dry terrain.

## Drainage and vegetation

| Inventory group | Count | Median distance, original MERIT mask | Median distance, finer MERIT mask | Within 250 m, original → finer | Median NDVI |
|---|---:|---:|---:|---:|---:|
| Floods missed by A | 59 | 1,003 m | 371 m | 10 → 20 | 0.769 |
| Floods caught by A | 135 | 262 m | 131 m | 67 → 87 | 0.563 |
| Inventory non-flood points | 194 | 1,307 m | 575 m | 13 → 34 | 0.825 |

The original and finer masks used the same roughly 90 m MERIT Hydro grid with minimum upstream areas of 10 and 1 km², respectively. These are modeled drainage lines. A finer mask identifies smaller channels while also moving more non-flood points close to drainage. Across all 388 labels, ROC-AUC for proximity alone was 0.7781 for the original mask, 0.7693 for the 5 km² mask, 0.7629 for the 1 km² mask, and 0.7676 for the local river lines bundled with the study. These are descriptive comparisons of individual distance measurements. They do not estimate the performance of a retrained model.

Using a descriptive joint screen of slope ≥4°, height above drainage ≥5 m, and NDVI ≥0.70, the profile occurred in 29 of 59 missed Laos floods, 2 of 135 caught Laos floods, and 47 of 75,000 flood points in A's original India training data. The screen also described 182 of 194 Laos non-flood points, many on much steeper terrain. It indicates a gap in the training examples, rather than a flood prediction rule.

## Radar label evidence

The published coordinates have binary inventory labels. The associated paper lists radar acquisition windows in 2018–2020, without a specific acquisition date for each point. Within each window the review used Sentinel-1A ascending imagery and a same-orbit pre-window median of at least three earlier clear acquisitions. Open-water change was screened using both VV and VH at 10 m after excluding high-occurrence permanent water. The screen required at least 70% observed area and at least 30% new-water signal inside a 45 m radius. Across 27 acquisition days, all 30 points had at least one observation meeting the coverage requirement.

| Wet signal at a missed point | Date of strongest signal | New water within 45 m | Earlier same-month recurrent water |
|---|---|---:|---|
| Inventory row 343 | 28 August 2018 | 71.1% | 0% of the area |
| Inventory row 275 | 29 September 2020 | 36.2% | 42.4% of the area |

The JRC history check defines recurrence at a 30 m pixel as water in at least 20% of previously observed months of the same name, with at least five observations. The 2018 point has stronger evidence for an unusual inundation event. The 2020 point has evidence of recurrent water in its neighborhood, so seasonal change remains plausible. The other 13 misses and all 15 non-flood comparisons showed no strong open-water signal in the searched scenes. The absence of a strong signal is inconclusive for a historical label, especially where vegetation obscures water or the actual label date is unknown.

## Files and sources

- `paired_sample_audit.csv` has the 30 audited coordinates, drainage and vegetation measurements, and strongest usable radar observation per location.
- `all_inventory_drainage.csv` has the drainage and terrain comparison for the full inventory.
- `radar_acquisition_checks.csv` has the 810 point-by-acquisition checks. `sources.json` records the acquisition and baseline product metadata.
- `wet_signal_seasonal_context.csv` has the same-month JRC history review for the two wet signals.

Sources: [Nam Ngum paper and radar windows](https://kyutech.repo.nii.ac.jp/record/2000832/files/10441355.pdf#page=6), [published inventory and local river lines](https://doi.org/10.17632/vhyykrs5pr.1), [MERIT Hydro](https://developers.google.com/earth-engine/datasets/catalog/MERIT_Hydro_v1_0_1) and [JRC Monthly Water History](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_MonthlyHistory).
