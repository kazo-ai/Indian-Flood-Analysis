# Third India-only training expansion

The new Extra Trees fit uses 63,186 Indian samples. It retains the
previous 46,988 rows and adds 16,198 balanced flood and observed-dry
cells from five satellite flood events.

| Area | DFO event | Source year | Added rows |
|---|---:|---:|---:|
| Ghaggar floodplain | 3674 | 2010 | 4,000 |
| Damodar–Hooghly reach | 4499 | 2017 | 4,000 |
| Cauvery drainage | 4001 | 2012 | 3,334 |
| Manipur River valley | 3208 | 2007 | 1,036 |
| Sharda–upper Ghaghara | 4171 | 2014 | 3,828 |

[Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) ·
[HydroBASINS](https://developers.google.com/earth-engine/datasets/catalog/WWF_HydroSHEDS_v1_Basins_hybas_5)

The candidate screen uses one cell per nominal 250 m source label pixel,
an Indian boundary mask, and a HydroBASINS drainage mask anchored to each
reach. It requires at least two clear views, at least 20% clear fraction,
and at most 10% mapped permanent water. Dry controls are 2–16 native pixels
from mapped flood cells. Both labels stay at least 50 km from the preceding
training locations. The selected data retain complete values for all
predictor families and equal class counts in each area. The candidate
table records why other grids were excluded. The Delhi 2023 flood proxy
raster was screened separately. It encodes likely flood pixels and
no-data background, so it supplies no verified dry class for this
sampling protocol.

The previous and new models both use the same 15 predictor families and
Extra Trees settings. India-only cutoff selection maximizes mean flood
F1 on the same three origin-region holdouts. The two Assam events stay
together. The Bihar and Kerala regions are the other selection groups.
The five newly added drainage areas also receive whole-area holdout
scores as a diagnostic. The final model fits all eligible India rows.
Both model hashes and cutoffs are locked before external scoring.

The four external rosters are unchanged. Point-level scores from the
previous checkpoint are verified against the preceding run. The external
score table has each model's locked cutoff and a comparison at the
previous model's shared cutoff. Some covariate layers postdate the
historical flood maps. The experiment measures retrospective
susceptibility classification on the sampled data.

## Reproduction

Run in the original workspace with the preceding training sets and
the four external rosters available. Earth Engine is needed for the
overlaid label grids and predictor extraction.

```sh
python work/india_events_round3/download_round3.py
python work/india_events_round3/prepare_round3.py
python work/india_events_round3/sample_round3.py
python work/india_events_round3/run_round3.py lock
python work/india_events_round3/run_round3.py score
```

The audit archive contains the selected training roster, input and model
hashes, cutoffs, holdout metrics, and external point-level predictions.
