# Wainganga flood and dry sample review

The review yielded **24 usable pairs** from 317 flood candidates. Each pair contains a flooded and a dry cell with all of Model A's 17 predictor families. Eleven pairs have zero detected recurring water in the flood cell. The other 13 passed the area threshold of at most 10% recurrent water.

| Flood evidence or screen | Candidates remaining |
|---|---:|
| Original 19 July 2022 radar flood candidates | 317 |
| Flood evidence in the separate 14 July radar acquisition | 123 |
| Agreement on both dates and low historical July water recurrence | 24 |
| Unique dry match supported on both dates | 24 |

The original flood labels use Sentinel-1 orbit 165 on 19 July 2022. The independent acquisition uses orbit 92 on 14 July. For the second pass, at least 70% of a cell needed sufficient observations and at least 50% needed to show new water relative to the same orbit's spring and early monsoon baseline. Sentinel-2 and Landsat scenes were screened, but none gave enough paired clear coverage for the 317 cells. The NRSC map used the original 19 July radar acquisition and focused on areas farther west. It provided no additional location-level confirmations in this candidate set.

The seasonal screen used July Sentinel-1 observations from 2017–2021 on orbit 165 and the JRC Landsat water history through 2021. The radar screen required valid observations in at least four prior Julys across at least 80% of the cell. Pixels were marked recurrent if they had water-like radar in at least two historical Julys, water on at least 20% of five or more observed Julys in the JRC record, or JRC long-term water occurrence of at least 80%. A cell passed when the combined recurring area covered at most 10% of its area. These thresholds are choices for this audit. They reduce the likelihood of seasonal water without establishing the cause of inundation in the field.

Dry candidates were screened for stable land on both 14 and 19 July and excluded near existing training points or inside the NRSC flood mask. Pairs have distinct coordinates within 4 km and differ by at most 30 m in elevation, 3° in slope, and 6 m in height above drainage. Matching minimized the sum of scaled differences in distance and terrain, without reusing controls. All 24 eligible flood cells were matched. The 48 rows are from one Indian flood event and have no duplicate locations in A's 150,000 rows.

- `matched_wainganga_samples.csv` contains the 48 rows. `pair_id` links wet and dry rows. `any_recurring_water` records the fraction of a wet cell flagged by the historical screen. A value of zero selects the stricter 11-pair subset.
- `flood_label_review.csv` contains the evidence and decisions for all 317 candidates.
- `review_summary.json` records source scenes, thresholds and counts.
- `eligible_dry_sample_pool.csv` contains the complete predictor rows eligible before the separate 14 July dry check.
- `../review_wainganga.py` runs the flood audit, the `pairs` stage and the `crosscheck-dry` stage. The NRSC color raster used by the audit is `nrsc_hi.png`, layer `mh_2022_19_07_06`, WMS 1.1.1 EPSG:4326, bounding box `(79.59, 19.58, 80.28, 20.95)`, 2048 × 4096 pixels.

Sources: [Sentinel-1 GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD), [NRSC 19 July 2022 inundation map](https://ndem.nrsc.gov.in/documents/Disaster_Document/2022/MH/mhflood50dsc19072022_0600hrs/mhflood50dsc19072022_0600hrs_map.pdf#page=1), and [JRC Monthly Water History](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_MonthlyHistory).
