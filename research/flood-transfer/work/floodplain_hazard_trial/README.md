# Floodplain and modeled depth predictors on the 150k India cohort

This experiment compares the frozen 17-predictor India Extra Trees
model with a fit that adds three predictors. Both use the same 150,000
Indian samples, 400-tree settings, preprocessing, and four test rosters.

| Added predictor | Definition |
| --- | --- |
| Geomorphic floodplain fraction | Fraction of the 750 m neighborhood in the GFPLAIN250m floodplain. |
| Modeled river flood depth | JRC GloFAS 20-year river flood depth in metres. |
| Modeled coastal flood depth | WRI Aqueduct historical 100-year coastal flood depth in metres, without the subsidence scenario. |

The depth inputs are outputs of independent global flood models for
fixed flood magnitudes. They provide hazard context for retrospective
susceptibility classification. They do not encode the benchmark event
labels. Locations outside the modeled inundation extent have zero depth
in these layers. River depths flagged by GloFAS as spurious are treated
as missing and imputed from the active India training set. The new
inputs are sampled consistently on the GFPLAIN250m grid. Direct samples
at 64 grid-cell centers per site verify the dense extraction.

[GFPLAIN250m data description](https://doi.org/10.1038/sdata.2018.309) ·
[JRC GloFAS river flood hazard](https://developers.google.com/earth-engine/datasets/catalog/JRC_CEMS_GLOFAS_FloodHazard_v2_1) ·
[WRI Aqueduct Floods](https://developers.google.com/earth-engine/datasets/catalog/WRI_Aqueduct_Flood_Hazard_Maps_V2)

The pre-2000 Landsat water-frequency candidates were screened on a
250-point sample per site using a minimum of four equivalent years of
observations at each cell. Approximate coverage was 17.2% in India,
13.2% in Laos, 10.0% in Yangon, 4.4% in Yeoju, and 43.6% in Sylhet.
Those candidates were omitted before training. The retained coastal
hazard layer has positive depth at four of the 250 Yangon test points.

The same India holdouts select the cutoff by mean flood F1 and rank the
models by mean ROC-AUC. Assam 2020 and 2022 remain grouped. Other Indian
reach exclusions remain identical to the preceding model. Locks are
written before evaluation. Results include each fit at its India-only
cutoff and both fits at the prior 17-predictor cutoff. The external
rosters have been reused across experiments. Both training sets retain
older Barak Valley points near the Sylhet benchmark.

## Results

| Site | 17 predictors at 0.24 | 20 predictors at 0.27 | 20 predictors at shared 0.24 |
| --- | ---: | ---: | ---: |
| Laos | 84.28% | 83.25% | 84.28% |
| Yangon | 65.20% | 64.80% | 65.20% |
| Yeoju | 84.01% | 70.73% | 74.62% |
| Sylhet | 64.60% | 67.73% | 66.48% |

The 20-predictor model increases mean India holdout ROC-AUC from 0.7946
to 0.8051 and mean India holdout flood F1 from 0.7635 to 0.7772. The
mean accuracy across the four external sites decreases from 74.52% to
71.63% at the locked cutoffs. Laos ROC-AUC rises from 0.8947 to 0.9174.
Yangon ROC-AUC is 0.5105 with the new layers. Sylhet has the largest
accuracy gain, and Yeoju has the largest accuracy loss. Each site keeps
its original test labels and sample locations.

## Reproduction

The original workspace must contain the frozen 17-predictor checkpoint,
its sampled predictor tables, the 150k India training sources, and the
same external rosters. Earth Engine is required for the first command.

```sh
python work/floodplain_hazard_trial/sample_hazards.py india laos yangon yeoju sylhet
python work/floodplain_hazard_trial/run_hazards.py lock
python work/floodplain_hazard_trial/run_hazards.py score
python work/floodplain_hazard_trial/run_hazards.py verify
```
