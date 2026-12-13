# Additional Indian flood samples for the Laos terrain gap

This is a data search completed on 12 December 2026. It does not change Model A, its 150,000 training rows, its cutoff, or its reported accuracy. The search identifies additional flood-labelled locations within two Indian events that are already represented in A.

## What was found

| Event | Satellite date or event period | Flood pixels screened | Flood points already in A | Additional candidates with all A predictors |
|---|---|---:|---:|---:|
| Krishna–Tungabhadra | 25 September–12 October 2009 | 9,182 | 342 | 81 |
| Wainganga | 19 July 2022 | 15,735 | 2,000 | 317 |

The 398 candidates have all 18 numerical columns used by A's 17 predictor families. Aspect is represented by two columns. The table reports the initial screen. The follow-up review below covers Krishna.

## Krishna label review

Landsat 5 and 7 supplied pre-event observations from 9–26 September 2009 and event observations from 4, 11 and 12 October. The review applied cloud, shadow and saturation masks, then compared water and dry land at 30 m resolution over the entire MODIS label cell. The screen required paired clear coverage over at least 70% of the cell and new water over at least 50%. New water required dry observations on at least two pre-event dates and no pre-event water detection at the same 30 m pixel.

| Landsat review of 81 flood candidates | Count |
|---|---:|
| Newly observed water on 11 October | 3 |
| Clear coverage on at least one date, with weak or absent water change | 2 |
| Insufficient paired clear coverage | 76 |

Each of the three newly wet cells has a dry match on the same date, 1.4–3.0 km away. Dry matches were at least 125 m from the original training coordinates and within 30 m elevation, 3 degrees slope and 6 m height above drainage of their corresponding wet cell. The six rows have complete values for all of A's predictor families.

The three wet cells have recurrent October water. About 75–88% of each cell met the recurrence criterion in the JRC Monthly Water History for 1984–2008. This criterion requires water in at least 20% of observed Octobers per pixel, with at least five observed Octobers. Seasonal water is therefore a plausible explanation for the detected change. Set the three pairs aside from any model refit pending stronger evidence tying inundation at those locations to the 2009 flood. The 4 October NRSC map documents the regional event, but the public sources reviewed did not provide a georeferenced map of that date for checking these coordinates.

- `krishna_label_review/flood_label_review.csv` contains coverage estimates and results for all 81 locations.
- `krishna_label_review/matched_krishna_samples.csv` contains the six paired rows for review.
- `krishna_label_review/review_summary.json` records the thresholds, Landsat product IDs, matching rules and historical water statistics.
- `review_krishna.py` recreates the review using Earth Engine.

Sources: [USGS Landsat Collection 2 Level 2](https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products), [JRC Monthly Water History](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_MonthlyHistory) and [Pekel et al. (2016)](https://doi.org/10.1038/nature20584), and [NRSC flood atlas, 4 October 2009 map](https://www.nrsc.gov.in/nrscnew/assets/pdf/DMSP/FloodAffectedAreaAtlas_Digital.pdf#page=33).

## How the screen was chosen

Original A misses 59 of the 194 flood-labelled Laos points. The medians at those missed points are elevation 248 m, slope 8 degrees, HAND 15.8 m, distance to mapped river 1,003 m, and NDVI approximately 0.769. HAND means height above the drainage represented by the MERIT Hydro layer. It is not measured flood depth.

The candidate screen uses elevation 150–800 m, slope 4–20 degrees, and HAND 5–50 m, inclusive, followed by availability of soil texture and all of A's other predictors. This is a broad, descriptive terrain screen. It was informed by the already inspected Laos errors. River distance and NDVI were checked descriptively rather than used as selection filters.

| Group | Median elevation | Median slope | Median HAND | Median NDVI |
|---|---:|---:|---:|---:|
| Laos floods missed by A | 248 m | 8 degrees | 15.8 m | 0.769 |
| Additional Krishna candidates | 175 m | 6 degrees | 9.3 m | 0.296 |
| Additional Wainganga candidates | 207 m | 5 degrees | 6.4 m | 0.328 |

The candidates partly address the terrain gap. Their vegetation differs substantially from the missed Laos points. They should not be described as a complete environmental match or as evidence of an accuracy increase.

## Data evidence and checks

The Krishna label source is Global Flood Database event 3551, using the existing India mask, Krishna basin mask, at least two clear observations, clear fraction at least 0.20, and permanent-water fraction at most 0.10. Its MODIS flood labels have approximately 250 m resolution. The earlier 50 km separation from the training footprint preceding this event is preserved.

The Wainganga source is the existing same-track Sentinel-1 flood-change classification for 19 July 2022. It uses at least 80% usable coverage and at least 50% detected new water per nominal 100 m label cell. The original 50 km separation from preceding training coordinates is preserved. These are our derived satellite labels, rather than NRSC's pixel labels.

The existing flood maps and the independent references below support the occurrence of the events. The Krishna review used independent imagery for the water-change check. The Wainganga candidate labels await a separate review. Coarse mixed pixels, reservoir margins, terrain effects, and seasonal changes can affect the labels.

All original 150,000 training coordinates were checked against the candidate coordinates, rounded to seven decimal places. Candidate coordinates do not duplicate those training locations or each other. All A predictor values were checked for missing and infinite values. The extraction reuses the original predictor definitions, projections, and source layers. `candidate_checks.json` records the completed checks and the combined file's hash.

The cached Krishna sample audit also found that 2,058 of its original 2,400 flood-labelled samples were excluded because soil texture was missing. Those excluded samples are not included among the 81 newly identified candidates. Missing soil values need investigation before any recovery attempt.

## Files

- `additional_india_flood_candidates.csv`: 398 candidate coordinates, event and source metadata, flood label, source-grid row/column, and A's 18 predictor columns.
- `candidate_summary.csv`: event counts and terrain/vegetation summaries.
- `candidate_checks.json`: completeness and duplication checks.
- `cached_event_audit.csv`: audit of 52 cached event sample tables. The terrain screen is descriptive and does not independently verify their labels.
- `krishna_all_flood_terrain.csv` and `wainganga_all_flood_terrain.csv`: the complete terrain scans before candidate selection.
- Individual candidate, predictor, and summary files retain the per-event results.
- `scan_krishna.py`: rerunnable search. Its optional event argument accepts `krishna_2009` or `wainganga_2022`.

## Use in a later experiment

Review candidate labels, prepare reliable nearby dry controls, and choose any resampling rule on Indian event/basin holdouts. Keep the total at 150,000 rows by replacing existing rows rather than appending. Group all samples from the same event and overlapping basin when holding them out. Choose any model changes and cutoff using India only.

Because Laos errors informed this search, subsequent Laos results are exploratory even if the cutoff is selected only on India. An untouched foreign dataset is needed to independently confirm any claimed transfer improvement. There is no new accuracy, AUC, F1, or flood-recall result from this search.

## Independent references

- [Ramachandraiah (2011), Coping with urban flooding: a study of the 2009 Kurnool floods, India](https://doi.org/10.1177/0956247811418733).
- [Global Flood Database v1 documentation](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1).
- [NRSC Maharashtra floods 2022 report](https://ndem.nrsc.gov.in/documents/Disaster_Document/2022/MH/mhflood50dsc17082022_1000hrs/mhflood50dsc17082022_1000hrs_report.pdf). Its satellite-acquisition table lists 17 and 19 July 2022. The report also covers later August flooding.
- [NRSC Flood Affected Area Atlas of India](https://www.nrsc.gov.in/nrscnew/assets/pdf/DMSP/FloodAffectedAreaAtlas_Digital.pdf).
