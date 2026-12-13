# Extra Trees trained on expanded Indian flood events

Both models use the same 15 predictor families and Extra Trees settings.
The reference uses the original 32,000 India rows. The expanded fit
adds 6,082 rows from three independent Indian drainage areas.

| Event | Label source | HydroBASINS level-5 main basin ID | Retained rows |
|---|---|---:|---:|
| Saurashtra coastal drainage, June 2015 | Global Flood Database DFO 4265 | 4050031830 | 1,644 |
| Chennai coastal drainage, November–December 2015 | Global Flood Database DFO 4309 | 4050028210 | 1,500 |
| Mahanadi delta, Cyclone Amphan, May 2020 | Mondal et al. Odisha Sentinel-1 inundation grids | 4050027100 | 2,938 |

[Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) ·
[Odisha radar maps](https://doi.org/10.5281/zenodo.4390084) ·
[HydroBASINS level 5](https://developers.google.com/earth-engine/datasets/catalog/WWF_HydroSHEDS_v1_Basins_hybas_5)

The label samples use one point at the center of each retained grid cell.
The two MODIS events use their native nominal 250 m grid, a minimum of
two clear views and 20% clear fraction, and at most 10% mapped permanent
water. The Odisha source uses published 10 m pre-event, post-event and
inundation rasters aggregated to a nominal 100 m grid. Flood cells show at
least 50% inundation and post-event water with at most 10% pre-event
water. Dry cells show at most 5% post-event water and zero mapped
inundation. Control cells are within approximately 0.5–4 km of eligible
flood cells inside the same Indian basin mask. The input bounding boxes,
dates and thresholds are recorded with each label file.

The extractor reuses the original raster definitions and verified them
on 24 original locations. For the added training data, require all 15
covariates to be available. Then retain equal label counts per drainage
area with seed 42. The original India rows use their previous training-only
imputation and categorical encoding. The filtered sites remain at least
390 km from the original India points. The GFD optical labels and Odisha
radar labels use different resolutions and observation criteria. The
2015 events also precede the dates of some of the fixed predictor layers.
The experiment estimates retrospective susceptibility classification.

## India-only model and threshold selection

Both fits use 400 trees, minimum leaf size 1, square-root feature
subsampling, balanced class weights and seed 42. Each model chooses one
cutoff by mean flood F1 over the same original India holdouts. The two
Assam years form one group. Bihar and Kerala form the other groups.
The expanded model can use the new basins when fitting the remaining
India data for those folds. The three new areas are also individually
held out for a secondary basin-transfer check. The cutoff grid ranges
from 0.05 to 0.95 by 0.01, with the larger cutoff breaking ties. Flood
calls require a score strictly above the chosen cutoff.

The final models are refitted on all eligible Indian rows, hashed, and
registered with their cutoffs before external scoring. Laos, Yangon,
Yeoju and Sylhet reuse the original point rosters, labels and raster
predictors. The baseline scores are compared point by point with the
previous 15-predictor predictions. A shared 0.37 cutoff is saved as a
diagnostic. External sites inform evaluation only.

## Reproduction

The original workspace supplies the legacy India and external data and
the validated 15-predictor extraction code. Network access is needed
only to recreate the downloaded source grids and feature samples.

```sh
python work/india_basin_expansion/download_labels.py
python work/india_basin_expansion/prepare_points.py saurashtra_2015 chennai_2015 odisha_2020
python work/india_basin_expansion/sample_features.py saurashtra_2015 chennai_2015 odisha_2020
python work/india_basin_expansion/run.py lock
python work/india_basin_expansion/run.py score
```

The results folder contains the new-basin sample roster, India
holdout predictions, cutoff search, frozen-model manifest, and external
scores and predictions. The download verifies the Odisha rasters against
their published checksums.
