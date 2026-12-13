# Extra Trees with local built-up fraction

The baseline uses the same 15 predictor families as the heavy-rainfall
experiment. The second model adds one feature from the GAIA 30 m annual
impervious-area dataset. The feature is the share of mapped impervious
cells in a circular neighborhood with a 300 m radius. Pixels assigned a
transition in 2017 or earlier count as impervious. Pixels without a mapped
transition by 2017 count as zero. The 2017 snapshot predates all four
India flood events. This is a proxy for roads, roofs and other paved
surfaces. GAIA uses binary pixel classes, so the feature is the fraction
of cells classified impervious.

[GAIA Earth Engine data catalog](https://developers.google.com/earth-engine/datasets/catalog/Tsinghua_FROM-GLC_GAIA_v10)

Both models use the same 32,000 points, labels and region folds. Assam 2020
and Assam 2022 are held out together. Bihar 2020 and Kerala 2018 are held
out separately. Both fits use 400 Extra Trees, minimum leaf size 1,
square-root feature sampling, balanced class weights and seed 42.
The 15-predictor refit is verified against the point-level predictions
from the earlier rainfall comparison.

For each outer fold, cutoff tuning uses only the two training regions.
Each inner model trains on one region and predicts the other. The cutoff
with the highest mean flood F1 across the inner regions is selected from
0.05 to 0.95 in steps of 0.01. The higher cutoff breaks ties. A score
above the cutoff is a flood call. The results also include both models at
a common 0.50 cutoff.

The summary averages accuracy, balanced accuracy, ROC-AUC and flood F1
equally across the three regions. Floods caught and false alarms sum all
folds. Each model sees 16,000 flood and 16,000 non-flood labels in the
holdouts. Accuracy and balanced accuracy agree because both classes
have equal counts in every region.

## Reproduction

With the prior 15-predictor India inputs and scripts in place, run:

```sh
python work/built_fraction/sample_built_fraction.py
python work/built_fraction/run_built_fraction.py baseline
python work/built_fraction/run_built_fraction.py built
python work/built_fraction/run_built_fraction.py compare
```

Earth Engine is needed for the first command. The included sampled layer
allows the fitting and comparison to run locally. The output CSVs
include the paired holdout predictions, cutoffs and full confusion counts.

## External transfer

Each configuration's cutoff is selected by maximizing mean flood F1 on its
saved out-of-region India scores. The three selection regions are Assam
(both years), Bihar and Kerala. Thresholds range from 0.05 through 0.95,
the largest tied value wins, and scores strictly above the cutoff count as
flood. The chosen cutoffs are 0.37 for the 15-predictor baseline and 0.38
with built-up fraction. Both pipelines are fitted on all 32,000 India rows
and their file hashes and thresholds are saved before external scoring.

Laos, Yangon, Yeoju and Sylhet reuse the earlier external rosters and the
same 15 base covariates. The extra feature uses the India GAIA layer and
the same circular neighborhood. Yeoju uses native raster windows, with
direct point samples to verify alignment and resolve pixel boundaries.
The saved baseline scores are checked against the prior point-level Extra
Trees scores. A common 0.50 diagnostic is included in the scores CSV.
These are retrospective susceptibility tests. The 2017 snapshot follows
the historical Yeoju floods, so the Yeoju results describe classification
with that snapshot.

```sh
python work/built_fraction/transfer_built_fraction.py lock
python work/built_fraction/sample_external_built_fraction.py
python work/built_fraction/transfer_built_fraction.py score
```

The sampling command needs Earth Engine and the previously prepared
public location sources, including the Yeoju archive. The downloaded
feature tables are included in the results bundle. The model lock and
point-level predictions are under `transfer_results`.
