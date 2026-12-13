# Predictor and cutoff selection on India, followed by external testing

## Selection rules

The source is the Indian-Flood-Analysis processed dataset at commit 67410121a0fddc5ebab70061c880d30c61b2834b. It contains 32,000 rows, four held-out event groups (Assam 2020, Assam 2022, Bihar 2020, Kerala 2018) and a balanced class sample in each event. The source labels are event-specific radar-derived labels. Each candidate is trained on three events and predicts the fourth, rotating through all four. The two Assam events share a region. This is an event holdout and does not simulate a new country. The candidate scores are used for selection, so they are not an independent estimate of the selected model's India performance.

Predetermined sets contain 2, 7, 11, or 15 predictor families. Every set uses 400 Extra Trees, square-root feature sampling, balanced class weights and seed 42. A minimum leaf size of either 1 or 10 is tried for each set. On the India event predictions we consider thresholds 0.05 through 0.95 in steps of 0.01. A score strictly above the cutoff is a flood call. The best candidate has the greatest unweighted mean flood F1 across the four events. Exact cutoff ties pick the higher cutoff. Candidate ties use mean ROC-AUC, smaller predictor set, then larger minimum leaf size. Accuracy, F1 and flood counts use the locked cutoff. ROC-AUC uses continuous scores and does not change with the cutoff. Preprocessing is fitted on India training folds only.

The selected configuration and a reference configuration are frozen before scoring external samples. The 11-family model is the reference if the winner uses a different family count. The 15-family model is the reference if 11 wins. The reference's leaf size and cutoff are also selected on India only. Both models are refit on all 32,000 India rows. locked_selection.json records the choices, checksums and India-fold results.

## Predictor definitions

The 2-family set is SRTM elevation and slope. The 7-family set adds slope direction (aspect), curvature, topographic wetness index (TWI), stream power index (SPI) and distance to a modeled channel. The 11-family set adds historical NDVI, land cover, rainfall climatology and surface soil texture. Definitions, source links, dates and encodings for those eleven families are in work/laos_shared/README.md.

The 15-family set also uses the following. These additions are derived entirely from terrain or drainage layers with no local flood labels.

- HAND, the MERIT height above the nearest drainage in meters.
- Relative elevation, the SRTM cell elevation minus the mean in a 300 m circular neighborhood.
- Local relief, the SRTM maximum minus minimum elevation in that 300 m circle.
- Channel fraction, the proportion of MERIT cells within 1 km with a contributing area of at least 10 square kilometers.

Missing numeric entries are filled with the India training-fold median. Categorical predictors use one-hot indicators with an explicit missing marker where available in training. Categories absent from fitting get all-zero indicators. Aspect is encoded as two directional components, both zero on flat cells. Pixel sizes differ by source layer. Evaluating 10 m labeled Yeoju cells does not make the underlying covariates 10 m measurements.

## External samples

- Laos. The same 388 locations as the prior benchmark (194 flood and 194 non-flood), from the public Nam Ngum table. DOI 10.17632/vhyykrs5pr.1. https://data.mendeley.com/datasets/vhyykrs5pr/1
- Yangon. The same 250 public Table S1 points (183 flood and 67 non-flood). The location columns were used to measure the India predictor definitions at each point. The authors' feature codes were not used by the locked model. https://doi.org/10.1016/j.susgeo.2026.100025
- Yeoju. The 308,154 cells in the first archived sampled repeat (154,077 mapped flood and 154,077 background). The five test partitions were merged exactly once. We derived cell centers from the archived grid transform and converted them to WGS84 for common feature extraction. The recovered labels match the authors' published grid labels. At 1,237 SRTM cell centers on ERA5-Land boundaries, rainfall was retrieved via point sampling to match the India extraction method. Raster retrieval was verified against direct point sampling on a random set of 64 locations. https://doi.org/10.1080/19475705.2026.2764487 and https://doi.org/10.22747/paper_data.20261016.72

No external rows or labels enter the selection program. The sites have been used in earlier exploratory work, and their labels and sampling conventions differ. These are retrospective evaluations of susceptibility classification. Some covariates, including 2017 MODIS land cover, postdate Yeoju's 2006 and 2013 flood records. These scores do not constitute a pre-event forecast test. Yeoju background cells do not establish observed non-flooding, and neighboring cells are spatially dependent. Sample positive prevalence varies across sites.

## Locked results

India event selection chose 15 families, Extra Trees minimum leaf size 1 and cutoff 0.26. Mean held-out India ROC-AUC was 0.8488 and mean flood F1 was 0.8304. The 11-family reference used minimum leaf size 1 and cutoff 0.16. Its mean held-out ROC-AUC was 0.8071 and F1 was 0.8095.

| Site | Predictor families | Cutoff | Accuracy | ROC-AUC | Flood F1 | Flood labels caught | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Laos | 15 | 0.26 | 73.97% | 0.9029 | 0.6599 | 98/194 | 5 |
| Laos | 11 | 0.16 | 79.90% | 0.8817 | 0.7692 | 130/194 | 14 |
| Yangon | 15 | 0.26 | 66.80% | 0.5245 | 0.7909 | 157/183 | 57 |
| Yangon | 11 | 0.16 | 70.00% | 0.5121 | 0.8193 | 170/183 | 62 |
| Yeoju | 15 | 0.26 | 81.26% | 0.8664 | 0.8388 | 150,198/154,077 | 53,865 |
| Yeoju | 11 | 0.16 | 60.36% | 0.7979 | 0.7161 | 154,033/154,077 | 122,117 |

The 15-family fit had higher ROC-AUC in all three external samples. Its locked binary accuracy and F1 improved in Yeoju and decreased in Laos and Yangon relative to the 11-family fit at its own India-selected cutoff. The accuracy of calling all 250 Yangon locations flood is 183/250 (73.20%), which exceeds both locked models on this sampled inventory.

## Reproduction

Extract the bundle at the project workspace root. Put the original India CSV under work/repo/data/processed/flood_dataset.csv and the publicly released Yeoju_reproducibility.zip in Downloads. Set FLOOD_GEE_PROJECT to your authorized Earth Engine project. scikit-learn 1.8.0, Python 3.14, pandas, scipy, pyproj, NumPy and the Earth Engine Python client were used.

    python work/locked_transfer/extract_common.py india laos yangon yeoju
    python work/locked_transfer/benchmark_locked.py select
    python work/locked_transfer/benchmark_locked.py test

The first call can be skipped when using the bundled sampled tables. To reproduce the selection from scratch, move the bundled results directory aside so the command creates a fresh lock and model files. The supplied verifier can check all scores directly from the existing lock and predictions without retraining. The previous shared India and Laos eleven-family sample tables are required and included. External test labels and positions can be reconstructed from the cited input releases. The lock includes a checksum of each fitted model and was verified before opening external outcomes.
