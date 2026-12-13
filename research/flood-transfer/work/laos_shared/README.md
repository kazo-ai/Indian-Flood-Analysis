# India-to-Laos transfer with 11 shared predictor families

The benchmark trains the Indian project’s M21 Extra Trees configuration on 32,000 points from Assam 2020, Assam 2022, Bihar 2020 and Kerala 2018. Every external run scores the same 388 coordinate–label pairs in Mangkhaseum et al. (194 flood, 194 non-flood). Coordinates are used to extract raster values and excluded from the model. The Laos labels are read locally for scoring. No target labels or threshold selection entered training.

## Inputs and extraction

- India’s processed CSV is at Indian-Flood-Analysis commit 67410121a0fddc5ebab70061c880d30c61b2834b. Its SHA-256 is 2758725759573f860d4f906d263d9dc21144c3afb3a18000696ea9e4861f1825.
- The Laos labels and UTM zone 48N coordinates are from Binary/flood5_1.csv inside Binary Data.zip, Mendeley Data v1 DOI 10.17632/vhyykrs5pr.1. Their order is retained. The archived predictor class codes were not used.
- Elevation, whole-degree slope and aspect, and 8-neighbor Laplacian curvature come from 1-arc-second USGS SRTMGL1 v3. Earth Engine Terrain.products provides the integer slope and aspect.
- TWI is log(A/tan(slope)). SPI is log(1 + A × tan(slope)), with specific catchment area A approximated as MERIT Hydro upstream m² divided by 90 m. Upstream area is capped below at 0.01 km² and slope tangent at 0.001 before deriving both indices.
- Distance in meters to a MERIT Hydro cell with at least 10 km² upstream area, capped at 5 km.
- Median NDVI from MOD13Q1 between 2013 and 2017 inclusive, using SummaryQA 0 and 1, scaled by 0.0001.
- MODIS MCD12Q1 2017 IGBP land-cover class.
- ERA5-Land monthly precipitation totals across 2008–2017 inclusive, converted to mean annual mm. Negative monthly accumulation estimates were set to zero.
- OpenLandMap surface USDA soil texture at 0 cm, a standardized proxy for the paper’s local soil-type class.

The same sources, dates and extraction steps are used for India and Laos. The condition variables are measured on the SRTM sampling grid using nearest sampling of the other products at their own native resolutions. The 11 are harmonized predictor families inspired by the paper, not a clone of the authors' local layers or discretization. Land cover, vegetation and precipitation reflect historical periods, not event-specific rainfall or current forecasts.

## Experiments

- Prior 2. Refit the previously reported India model with the original training elevation/slope and Mapzen/Skadi terrain at the Laos locations. Scores match the archived predictions and are included as historical context.
- Shared 2. SRTM elevation and integer slope sampled by the new common procedure, the main control for the expanded predictor sets.
- Shared 7. Adds aspect, curvature, TWI, SPI and river distance.
- Shared 11. Adds NDVI, land cover, rainfall and soil texture to Shared 7.

Aspect is encoded as sine and cosine, with both components zero for flat cells. Categorical predictors use one-hot encoding. Missing category codes get a marker and unknown categories are ignored by the encoder. Continuous missing values receive the corresponding India training median. The fit uses 400 Extra Trees, sqrt feature sampling, balanced class weights, minimum leaf size of one and seed 42. A score strictly above 0.50 is classified as flood. Accuracy and F1 depend on this threshold. ROC-AUC uses all score ranks. Controls hold out each Indian event in turn with preprocessing fitted only on the other three events.

## Files

- sampled/india.csv and sampled/laos.csv contain the extracted values. rid is a zero-based row number into the source tables. Labels for India remain in the original repository.
- results/laos_transfer_comparison.csv contains the four paired transfer comparisons and confusion counts.
- results/laos_transfer_predictions.csv holds probabilities by Laos row for audit or plotting.
- results/india_event_controls.csv gives the four India event holds for each shared predictor set.
- extract.py and evaluate.py contain the sampling and evaluation. Extract the work folder into the workspace root and restore the exact India CSV at work/repo/data/processed/flood_dataset.csv. Run python work/laos_shared/evaluate.py to reproduce the evaluation from the bundled raster samples. Set FLOOD_GEE_PROJECT to your authorized Earth Engine project and run python work/laos_shared/extract.py to resample. Evaluation uses scikit-learn 1.8.0, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6, and the extracted CSVs.

## Results

| India-trained fit | Accuracy in Laos | ROC-AUC | Flood F1 | Flood points found |
| --- | ---: | ---: | ---: | ---: |
| Prior 2, using the earlier terrain extraction | 50.26% | 0.7031 | 0.0203 | 2 of 194 |
| Shared 2 | 49.74% | 0.4947 | 0.0102 | 1 of 194 |
| Shared 7 | 52.06% | 0.6143 | 0.0882 | 9 of 194 |
| Shared 11 | 56.19% | 0.8817 | 0.2342 | 26 of 194 |

The sample contains 223 missing India rainfall values, 39 missing India soil texture values and 25 missing Laos soil texture values. Continuous imputation means an absent value takes its India training-fold median. Missing soil is encoded explicitly when available in training. All test points were retained. Two India distances above the river search cap were clipped to 5,000 m in evaluation.

Shared 2 is the paired control for the effect of adding predictor families. The prior two-predictor result uses a different extraction and fractional slope. Its different score illustrates sensitivity to predictor measurement, even when column names match. The median slopes were 2° in India and 16° in Laos. This is a single external inventory with balanced labels and gives evidence on those points, not a cross-country performance guarantee.

## Source documentation

- Laos benchmark data: https://doi.org/10.17632/vhyykrs5pr.1
- Laos study: https://doi.org/10.1080/19475705.2024.2357650
- India repository: https://github.com/kazo-ai/Indian-Flood-Analysis/tree/67410121a0fddc5ebab70061c880d30c61b2834b
- SRTM: https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003
- MERIT Hydro: https://developers.google.com/earth-engine/datasets/catalog/MERIT_Hydro_v1_0_1
- ERA5-Land: https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_MONTHLY_AGGR
- MODIS vegetation indices: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13Q1
- MODIS land cover: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD12Q1
- OpenLandMap soil texture: https://developers.google.com/earth-engine/datasets/catalog/OpenLandMap_SOL_SOL_TEXTURE-CLASS_USDA-TT_M_v02
