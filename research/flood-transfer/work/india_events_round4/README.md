# Extra Trees transfer after adding six Indian floods

The fit retains the 63,186 prior Indian rows and adds 18,736 samples with
complete values for the same 15 predictor families. Aspect is represented
by two numeric columns. Both models use a 400-tree Extra Trees classifier
and the same preprocessing and hyperparameters.

| Indian flood reach | Label image or archive window | Source | Retained rows |
| --- | --- | --- | ---: |
| Sabarmati | July 2007 | Global Flood Database 3120 | 1,304 |
| Machchhu–Little Rann | August 2007 | Global Flood Database 3160 | 1,432 |
| Upper Yamuna | September 2010 | Global Flood Database 3717 | 4,000 |
| Barak Valley | 23 May 2022 | Sentinel-1 | 4,000 |
| Gomati–Tripura | 21 August 2024 | Sentinel-1 | 4,000 |
| Wainganga | 19 July 2022 | Sentinel-1 | 4,000 |

The archive-based flood masks use observation counts, clear-view fractions,
and permanent-water masks. The newer flood labels are derived from
same-track Sentinel-1 change detection and nearby stable-dry controls.
Published flood reports corroborate those events. The study generates the
radar labels and does not use field verification. Each retained event has
equal flood and dry counts and at most 2,000 cells per class. The Ulhas
reach had fewer than 300 complete flooded cells and was dropped. All new
training points are at least 50 km from the previous India training points.

[Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) ·
[Sentinel-1 GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) ·
[NRSC Barak Valley flood coverage](https://www.nrsc.gov.in/nrscnew/2022_Floods.php?lang_code=en) ·
[Government of India Tripura flood report](https://ndmindia.mha.gov.in/ndmi/viewUploadedDocument?uid=NEW2173#page=11) ·
[NRSC Wainganga and Wardha flood report](https://ndem.nrsc.gov.in/documents/Disaster_Document/2022/MH/mhflood50dsc17082022_1000hrs/mhflood50dsc17082022_1000hrs_report.pdf)

The cutoff maximizes mean flood F1 across the original Assam, Bihar, and
Kerala holdouts. The Assam holdout combines both original years. The fit
for that fold also excludes Barak Valley. Fits leaving out each newly
added reach are reported as diagnostics. The primary cutoffs are 0.24
for the previous model and 0.28 for the 81,922-row model. Probabilities
must be strictly greater than the cutoff to count as flood. Both models
are also compared at the shared previous cutoff of 0.24.

The comparison uses unchanged Laos, Yangon, Yeoju, and Sylhet test rosters.
The previous checkpoint reproduced its saved external scores at the
individual-cell level. Primary Laos accuracy moved from 79.38% to 79.64%,
which amounts to one additional correct classification among 388 points.
Laos ROC-AUC went from 0.9116 to 0.9166. At the common 0.24 cutoff, the
81,922-row fit reached 82.22% on Laos.

## Sylhet geographic sensitivity check

Barak Valley and Tripura come within 0.094 km and 34.796 km of the
Sylhet test roster, respectively. The sensitivity fit drops both entire
events. It uses 73,922 rows and selects its cutoff again using India
holdouts. The 50 km separation check uses test coordinates alone. The
nearest Indian training point to Sylhet for this fit is 89.47 km away.
[Sylhet June 2022 sample](https://doi.org/10.5281/zenodo.23334392)

The sensitivity fit locked a cutoff of 0.25. Sylhet accuracy was 64.35%,
compared with 63.79% for the 63,186-row model and 65.10% for the full
81,922-row fit. It caught 9,995 of 10,000 floods and triggered 7,126 false
alarms. Laos accuracy was 80.15%, with ROC-AUC 0.9078, flood F1 0.7586,
121 of 194 floods caught, and four false alarms.

The four test rosters have been reused across experiments. Some predictor
layers also postdate historical flood labels. The results describe a
retrospective flood susceptibility benchmark on the sampled locations.

## Reproduction

Run from the original workspace with the preceding India training sets,
frozen 63,186-row checkpoint, and external test rosters available. Label
and predictor retrieval use an authorized Earth Engine project. The
archive includes scripts, derived labels, sampled predictors, model and
input hashes, cutoff searches, and point-level predictions. The saved
joblib models are separate files in the workspace.

```sh
python work/india_events_round4/download_round4.py
python work/india_events_round4/prepare_round4.py
python work/india_events_round4/sar_labels.py
python work/india_events_round4/prepare_sar.py
python work/india_events_round4/sample_round4.py
python work/india_events_round4/run_round4.py lock
python work/india_events_round4/run_round4.py score
python work/india_events_round4/verify_round4.py
python work/india_events_round4/run_round4.py lock --sylhet-buffer
python work/india_events_round4/run_round4.py score --sylhet-buffer
python work/india_events_round4/verify_round4.py --sylhet-buffer
```
