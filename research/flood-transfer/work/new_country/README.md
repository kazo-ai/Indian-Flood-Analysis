# Locked comparison in Sylhet, Bangladesh

This external test compares two India-trained Extra Trees models. The full
model uses 15 predictor families and calls flood at scores strictly above
0.26. The 14-family model omits local relief and uses the previous India-only
cutoff of 0.29. The same 32,000 Indian training rows, feature definitions,
training code and seed reproduce the 14-family model from the prior ablation.
Its probabilities matched the previous predictions exactly on all 388 Laos
points, all 250 Yangon points and 4,096 Yeoju cells selected with seed 42.
The full model's saved checksum was verified before evaluation. The model
fingerprints and exact columns are in results/frozen_models.json.

## Independent sample

Riad and Hamim published the Sylhet haor basin flood archive under CC BY 4.0
at https://doi.org/10.5281/zenodo.23334392. The test uses their entire
20,000-cell balanced 2022 sample, including 10,000 flooded and 10,000
non-flooded cells. The sampling universe excludes cells with at least 50%
permanent-water coverage. Flood labels use a threshold of at least 50%
Sentinel-1 mapped flood fraction of each 90 m cell. The verified input
archive is Zenodo_part1_code_docs_tables_floodmaps.zip, MD5
a13cbb61c0dc09d5ddbe2ea20b80a386. Within it, results/train_sample.csv supplies
labels and raster indices. The affine transform of flood2022_fraction_90m.tif
locates each sample at its cell center in EPSG:32646. The coordinates were
transformed to WGS84. Every label was confirmed against the published
flood-fraction raster. The nearest Bangladesh test cell is approximately
89.5 km from the closest India training point.

These are retrospective results on a deliberately balanced sample of 90 m
cells in Sylhet. Test scores describe that sample. The archive's original
predictor columns were unused in this test. We extracted all predictors
from the same public layers and formulas used for building the India
models, including the same historic rainfall, land-cover and NDVI windows.
Missing measurements are handled by the stored training-only preprocessing.
Both models were scored on the same roster.

## Results

| India-trained fit | Cutoff | Accuracy | ROC-AUC | Flood F1 | Flood cells found | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 15 predictor families | 0.26 | 64.02% | 0.8505 | 0.7353 | 9,994/10,000 | 7,191 |
| 14 predictor families without local relief | 0.29 | 65.07% | 0.8389 | 0.7409 | 9,988/10,000 | 6,974 |

At the India-selected cutoffs, the reduced model was correct on 211 more
cells, for a 1.055 percentage-point accuracy gain. It avoided 217 false
alarms and missed six additional flooded cells. The full model ranked
flooded cells better by ROC-AUC. The 10 km block bootstrap interval for
reduced-minus-full accuracy on this sample was 0.81 to 1.31 percentage points.

## Reproduction

Files in this bundle are rooted at the original workspace path. Reuse the
earlier locked-transfer and ablation outputs under work/locked_transfer,
work/laos_shared and work/predictor_ablation. The preserved full model
and source data files referenced by the previous manifests should be in
their original locations. The new preparation script reads only the public
Sylhet archive. No research code from that archive is executed.

With Python 3.14, scikit-learn 1.8.0, pandas, pyproj, rasterio and the Earth
Engine Python client, run these commands from the workspace.

    python work/new_country/prepare_sylhet.py
    python work/new_country/new_test.py freeze
    python work/new_country/new_test.py extract
    python work/new_country/new_test.py score
    python work/new_country/verify_sylhet.py

The extraction uses an authorized Earth Engine project and can be skipped
when using the bundled sampled_predictors.csv and sampling_manifest.json.
The score verifier recalculates all metrics and counts directly from the
bundled predictions.csv. It also gives a descriptive paired accuracy
interval from 10,000 bootstrap resamples of the archive's 10 km blocks.
