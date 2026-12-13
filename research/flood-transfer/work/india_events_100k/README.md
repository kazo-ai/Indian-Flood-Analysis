# India-only Extra Trees expansion to 100,000 samples

The refit keeps all 81,922 rows from the preceding India-only model and
adds 18,078 rows from eight documented Indian floods. The predictor
definitions, preprocessing, Extra Trees configuration, and four external
evaluation rosters are unchanged. Aspect is represented by two numeric
columns within the 15 predictor families.

The added flood and dry labels come from Sentinel-1 same-track change
detection. A sampled cell has at least 80% usable coverage. Flood cells
have at least 50% newly darkened water coverage. Dry controls have at
least 80% stable land and lie near flood cells. The label screen excludes
stable surface water. Each retained event contributes equal numbers of
complete flood and dry samples, with no more than 2,000 of each. The
cohort is chosen before training by source eligibility and sample
availability. The event plan records the per-event caps and provides
exactly 100,000 total training rows.

[Sentinel-1 data catalog](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD)

| New reach | Sentinel-1 acquisition | Independent event documentation |
| --- | --- | --- |
| Rapti–Balrampur | 10 October 2022 | [NRSC flood map](https://ndrf.nrsc.gov.in/documents/Disaster_Document/2022/UP/upflood50dsc10102022_1800hrs/upflood50dsc10102022_1800hrs_vap1.pdf) |
| Upper Brahmaputra–Majuli | 6 July 2024 | [Assam flood report](https://www.asdma.gov.in/pdf/flood_report/2024/Daily_Flood_Report_04.07.2024.pdf) |
| Subarnarekha–Balasore | 22 September 2024 | [NRSC flood report](https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/OD/odflood50dsc19092024_1800hrs/odflood50dsc19092024_1800hrs_report.pdf) |
| Panchganga–Kolhapur | 22 July 2021 | [National situation report](https://ndmindia.mha.gov.in/ndmi/viewUploadedDocument?uid=D320#page=3) |
| Lower Beas–Kapurthala | 9 July 2023 | [NRSC flood map](https://ndem.nrsc.gov.in/documents/Disaster_Document/2023/PB/pbflood50dsc11072023_1000hrs/pbflood50dsc11072023_1000hrs_map.pdf) |
| Budameru–Vijayawada | 1 September 2024 | [IMD Monsoon Report](https://imdpune.gov.in/Reports/Monsoon_Report/monsoon_report_2024.pdf#page=162) |
| Middle Mahanadi–Sonepur | 14 August 2022 | [Odisha flood report](https://srcodisha.nic.in/calamity/Report%20on%20Flood%20%26%20Heavy%20rain%20August%202022.pdf#page=36) |
| Ganga–Bhagalpur | 22 September 2024 | [Prasar Bharati flood report](https://newsonair.gov.in/over-10-lakh-people-affected-due-to-flood-in-bihar/) |

The cutoff rule uses the highest mean flood F1 over the same original
Assam, Bihar, and Kerala holdout points. The two original Assam years
are kept together. The Assam training fold also excludes Barak Valley
and the new Upper Brahmaputra samples. The Bihar training fold excludes
Ganga–Bhagalpur. Whole new reaches are held out separately as diagnostics.
The 81,922-row classifier and its cutoff are verified against its lock.
The new model is frozen before external scoring. The external table also
reports both models at the shared prior cutoff as a diagnostic.

## Results

| External site | 81,922 rows at 0.28 | 100,000 rows at 0.26 |
| --- | ---: | ---: |
| Laos | 79.64% | 82.22% |
| Yangon | 65.20% | 64.80% |
| Yeoju | 85.71% | 85.74% |
| Sylhet | 65.10% | 64.65% |

The 100,000-row model reaches 81.44% accuracy in Laos at the shared 0.28
cutoff. At its own India-selected cutoff, it catches 127 of 194 floods
and gives two false alarms. The 81,922-row baseline catches 116 floods
and gives one false alarm. ROC-AUC on Laos changes from 0.9166 to 0.9147.

The 100,000-row model inherits the earlier Barak Valley points close to
the Sylhet test area. The eight added events are at least 225 km from
those test locations and at least 50 km from earlier Indian training
locations. The distance audit records each minimum. The fixed external rosters
have been reused in earlier comparisons. Radar-derived labels and
historical geographic features describe retrospective susceptibility.

## Reproduction

Run in the original workspace with the preceding training rosters, frozen
81,922-row model, and four external evaluation sets available. Source
and feature retrieval use the authorized Earth Engine project.

```sh
python work/india_events_100k/download_events.py
python work/india_events_100k/sample_events.py labels
python work/india_events_100k/sample_events.py predictors
python work/india_events_100k/run_100k.py plan
python work/india_events_100k/run_100k.py lock
python work/india_events_100k/run_100k.py score
python work/india_events_100k/verify_100k.py
```

The audit archive includes label grids, predictor tables, model locks,
the event roster, cutoff searches, and saved point-level predictions.
The trained model file is available separately.
