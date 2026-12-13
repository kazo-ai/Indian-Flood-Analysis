# India-only Extra Trees expansion to 150,000 samples

This experiment retains the 100,000 rows from the preceding India-only
model and adds 50,000 complete rows from 14 documented flood events. It
keeps the 15 predictor families, preprocessing, and Extra Trees settings.
The 14 reaches contribute equal numbers of flood and observed-dry samples
within each event. The allocation uses as many samples per event as the
balanced target allows, accounting for complete predictor coverage. The
largest events contribute 4,944 rows each. The event plan was fixed before
training and excludes the overlapping 2007 Lohit reach in favor of the
2020 Tinsukia reach with more usable observations.

| Reach | Observation or archive period | Added rows |
| --- | --- | ---: |
| Pennar–Nellore | 1 November 2025 | 4,942 |
| Solani–Laksar | 12 July 2023 | 4,944 |
| Ganga–Buxar | 7 August 2025 | 4,944 |
| Ghataprabha–Mudhol | 26 October 2019 | 1,762 |
| Teesta–Jalpaiguri | 8 October 2025 | 1,848 |
| Lohit–Tinsukia | 10 July 2020 | 4,944 |
| Lower Luni–Jalore | 26 July 2017 | 4,944 |
| Chaliyar–Nilambur | 10 August 2019 | 2,066 |
| Kosi–Ramnagar | 21 October 2021 | 2,666 |
| Yamuna–Mathura | 19 July 2023 | 4,944 |
| Bhagirathi–Murshidabad | 2000 archive, DFO 1641 | 4,942 |
| Ganga–Varanasi | 2006 archive, DFO 2894 | 1,288 |
| Lower Ganges east of Kolkata | 2007 archive, DFO 3122 | 4,618 |
| Upper Brahmani–Rengali | 2008 archive, DFO 3382 | 1,148 |

Archive labels use observation counts, visibility, and permanent-water
masks. Radar labels use same-track Sentinel-1 change detection with
coverage and water-fraction screens and nearby stable land. The study
derives those labels from imagery. The four external site datasets are
used only for evaluation. New training points are at least
50 km from the preceding 100,000 training points. The inherited training
cohort still contains older Barak Valley points very close to Sylhet.

[Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) ·
[Sentinel-1 GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) ·
[NRSC Pennar mapping](https://ndem.nrsc.gov.in/documents/Disaster_Document/2025/AP/apflood50dsc02112025_1800hrs/apflood50dsc02112025_1800hrs_map.pdf) ·
[NRSC northern Kerala flood report](https://www.nrsc.gov.in/sites/default/files/pdf/DMSP/Kerala-floods-2019-webinput.pdf) ·
[Central Water Commission 2019–20 report](https://cdnbbsr.s3waas.gov.in/s3a70dc40477bc2adceef4d2c90f47eb82/uploads/2023/02/2023022089.pdf#page=58) ·
[West Bengal October 2025 flood account](https://www.wb.gov.in/north_bengal/pdf/Press_Release_NB.pdf) ·
[NRSC Yamuna flood report](https://ndrf.nrsc.gov.in/documents/Disaster_Document/2023/UP/upflood50dsc28072023_1800hrs/upflood50dsc28072023_1800hrs_report.pdf)

The two Assam years stay together. The cutoff is selected by the highest
mean flood F1 over the original Assam, Bihar, and Kerala holdout points.
New reaches in those states are withheld from the corresponding fits.
The final fit uses all India rows, and the model and its cutoff are
frozen before testing. The score table includes each model at its own
locked cutoff and both at the prior model's cutoff. All four test
rosters are the same as in the 100k run and have been reused in earlier
experiments. The results measure retrospective susceptibility on those
sampled locations.

## Results

| External site | 100,000 rows at 0.26 | 150,000 rows at 0.22 |
| --- | ---: | ---: |
| Laos | 82.22% | 83.51% |
| Yangon | 64.80% | 67.20% |
| Yeoju | 85.74% | 83.67% |
| Sylhet | 64.65% | 63.81% |

At the shared 0.26 cutoff, Laos accuracy for the 150k fit is 81.96%.
Laos ROC-AUC changes from 0.9147 to 0.8899. The 14 new cohorts are at
least 239 km away from the Sylhet test points. The audit includes the
full metrics, threshold sweep, prediction records, and per-event distances.

## Reproduction

Use the existing workspace with the prior India training tables, 100k
model checkpoint, and unchanged external rosters. Data extraction
requires an authorized Earth Engine project. The retained source grids
and predictor tables are included in the archive.

```sh
python work/india_events_150k/download_archive.py
python work/india_events_150k/download_radar.py
python work/india_events_150k/sample_events.py labels archive
python work/india_events_150k/sample_events.py labels radar
python work/india_events_150k/sample_events.py labels radar_reserve ramnagar_2021 bastar_2025 supaul_2024 mathura_2023
python work/india_events_150k/sample_events.py predictors archive
python work/india_events_150k/sample_events.py predictors radar
python work/india_events_150k/sample_events.py predictors radar_reserve
python work/india_events_150k/run_150k.py plan
python work/india_events_150k/run_150k.py lock
python work/india_events_150k/run_150k.py score
python work/india_events_150k/verify_150k.py
```
