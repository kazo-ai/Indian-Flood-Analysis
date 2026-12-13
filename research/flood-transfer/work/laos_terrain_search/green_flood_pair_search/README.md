# Indian flood pairs on green, raised terrain

The flood screen uses Model A's terrain and vegetation definitions and requires slope ≥4°, height above drainage ≥5 m, and NDVI ≥0.70. NDVI is the common MODIS median used by A, from 2013–2017. It describes the long-term vegetation around the location. All flood and dry rows are at least 30 m from the original 150,000 training coordinates.

The search produced **691 usable pairs (1,382 rows)**. Of the 694 independently supported flood candidates, 674 had a dry match for Kerala 2018 and 17 had one for Kerala 2019. Three 2018 flood candidates had no match under the stated rules. The median pair distance was 1.39 km. The flood medians were 7° slope, 8.1 m above drainage and 0.745 NDVI. The corresponding dry medians were 7°, 8.2 m and 0.748. All pairs were checked for unique coordinates, finite predictor values and the stated terrain and imagery thresholds.

## Review rules

1. Aim for fresh terrain matches in NRSC's georeferenced inundation maps for the 2018, 2019, and 2021 Kerala floods. Read NRSC's cyan inundation class separately from rivers and map decorations. Thin neighboring map pixels and review one representative in each 400 m grid block, giving priority to multi-map agreement.
2. Require two independently dated official observations, or an official observation from an independent acquisition plus a Sentinel-1 increase in surface water. The SAR check used a 25 m neighborhood, at least 70% observed area, a same-orbit baseline and at least 30% new water. Candidate flood rows needed all 17 of A's predictor families and adequate historical water evidence. The historical rule required at least half of the neighborhood to have three or more previously observed months of the same name, and at most 10% of the neighborhood to be flagged as recurrent or permanent water. Recurrent water meant two or more positive prior months and at least 20% of observed same-month records. These are satellite-supported labels.
3. Choose dry controls outside the sampled NRSC flood outlines. They also need at least 70% stable dry radar evidence and under 5% new water on the event radar pass. Each control is a distinct location from the same event, within 4 km of the paired flood point, with differences no larger than 40 m in elevation, 3° in slope, 6 m in height above drainage, and 0.10 NDVI. Dry NDVI is at least 0.65. Each control has all 17 of A's predictor families.

The pair count is for the screened locations, not an exhaustive inventory for India. The samples come from flood events used in the earlier project. Any India validation should keep all locations from the same flood together, including the original Kerala 2018 points and these additional 2018 locations.

## Outputs

- `matched_india_green_flood_pairs.csv` contains the matched flood and dry rows. Use `event` and `pair` together as the pair identifier. `flooded` is 1 for floods and 0 for dry controls.
- `pair_summary.json` records counts and Sentinel-1 scene IDs.
- `candidate_label_audit.csv` records the evidence and pass/fail results for the reviewed flood candidates.
- `search_counts.csv` lists the number of map and terrain matches before the label audit.
- `map_provenance.json` identifies the available maps and their geographic grids. If a map request failed, it was excluded from the search.

Sources: [NRSC flood map portal](https://bhuvan-app1.nrsc.gov.in/disaster/usrtasks/flood/flood.php?uname=empty), [NRSC 2018 radar acquisition report](https://ndem.nrsc.gov.in/documents/Disaster_Document/2018/KL/klflood50dsc21082018/klflood50dsc21082018_report.pdf#page=2), [NRSC 2019 Kerala flood report](https://www.nrsc.gov.in/sites/default/files/pdf/DMSP/Kerala-floods-2019-webinput.pdf), [Sentinel-1 GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD), and [JRC Monthly Water History](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_MonthlyHistory).
