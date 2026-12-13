# Extra Trees with an extreme-rainfall climatology predictor

The paired experiment uses the same 32,000 labeled India rows for both
models. The baseline uses the earlier 15 predictor families. The other
model adds a single ERA5-Land feature: calculate each calendar year's
largest consecutive three-day rainfall total, then average those maxima
over 2008–2017. Negative daily accumulations are set to zero. Windows
stay within their own calendar year. The predictor is in millimeters and
is sampled on the native rainfall grid. The feature period ends before
the earliest India flood label in the benchmark. The earlier mean annual
rainfall predictor is retained in both models.

Source: [ERA5-Land Daily Aggregated](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR).

The daily record was checked against the full ten-year date sequence.
Annual rainfall totals aggregated from the new daily download were also
compared with the separately sampled monthly ERA5-Land climatology.
The paired totals had a correlation of 0.999891. Ten coastal rainfall
cells in Kerala had no complete daily records, leaving 223 India rows
without the new feature. All 32,000 rows were retained. Missing numeric
values are filled with the active training partition's median.

## Regional holdouts

- Assam holds out both 2020 and 2022 at once, with 8,000 flood and 8,000
  non-flood labels. The outer training data are Bihar and Kerala.
- Bihar holds out its 2020 event, with 4,000 flood and 4,000 non-flood
  labels. The outer training data are Assam and Kerala.
- Kerala holds out its 2018 event, with 4,000 flood and 4,000 non-flood
  labels. The outer training data are Assam and Bihar.

The Extra Trees setup uses 400 trees, minimum leaf size 1, square-root
feature subsampling, balanced class weights, and seed 42. Training-only
imputation and categorical encoding use the earlier baseline settings.
Within each outer fold, rotate the two training regions as inner holdouts.
Choose each model's cutoff by the mean of their two flood-class F1
scores, from 0.05 through 0.95 in 0.01 steps. The higher cutoff breaks
ties. A flood call requires a score strictly above the cutoff. The same
predictions are also scored at a common 0.50 cutoff.

AUC, F1, accuracy, and balanced accuracy in the summary average the
three regions equally. Confusion counts are summed, covering 16,000
flood and 16,000 non-flood labels per model and cutoff policy. Accuracy
equals balanced accuracy in each fold because each region's sample is
class-balanced. Transfer outside India requires separate evaluation.

## Files and reproduction

- `results/fold_comparison.csv` reports both cutoff policies per region.
- `results/three_region_summary.csv` reports the equal-region means and counts.
- `results/*_holdout_predictions.csv.gz` contain all point-level predictions.
- `rainfall/annual_cells.csv` contains the annual climate aggregates at native resolution.
- `rainfall/india_extra_predictor.csv` contains the joined 16th feature.

Run these commands from the project workspace. Earth Engine access is
required only to recreate the rainfall CSVs. The model scripts use the
existing sampled India tables at `work/laos_shared/sampled/india.csv`
and `work/locked_transfer/sampled/india.csv`.

```sh
python work/rainfall_ablation/rainfall.py
python work/rainfall_ablation/run.py baseline
python work/rainfall_ablation/run.py rainfall
python work/rainfall_ablation/combine.py
```

## External transfer with the India models

The external experiment selects one cutoff per feature set by averaging
flood F1 across the three India out-of-region prediction sets. Each
candidate threshold goes from 0.05 through 0.95 in 0.01 steps. The highest
threshold breaks ties. Those India predictions are used for cutoff selection.
Both cutoffs are 0.37. Both Extra Trees pipelines are then trained on
all 32,000 India rows and locked with model and input hashes before external
scoring. The models also have a common 0.50 diagnostic in the results CSV.

Laos, Yangon, Yeoju, and Sylhet reuse their prior external locations, labels
and 15 base predictors. Their native-cell rainfall features use the same
2008–2017 definition as India. Predictions from the refitted 15-predictor
model are checked against its earlier scores at every location. Where
rainfall is missing the 16-predictor pipeline uses the India training
median. These are retrospective susceptibility tests. Some rainfall and
other base covariates postdate the historical Yeoju floods.

- `transfer_results/india_model_lock.json` stores model hashes and cutoffs.
- `transfer_results/external_scores.csv` stores metrics and confusion counts
  for both models, both cutoff policies, and all four sites.
- `transfer_results/*_predictions.csv.gz` stores external point scores.
- `external_rainfall/*.csv` stores sampled rainfall values and annual aggregates.

Run from the same project workspace after creating the India rainfall layer
and region holdout predictions. The external feature preparation needs
Earth Engine and the earlier public coordinate files, including the Yeoju
archive in Downloads. The scoring command can reuse downloaded features.

```sh
python work/rainfall_ablation/transfer.py lock
python work/rainfall_ablation/sample_external.py
python work/rainfall_ablation/transfer.py score
```
