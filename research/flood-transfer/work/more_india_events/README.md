# Extra Trees with additional Indian river-basin events

The new fit keeps the same 15 predictor families, 400 Extra Trees,
minimum leaf size 1, square-root feature subsampling, balanced class
weights, and seed 42. It retains the previous 38,082 India rows and
adds 8,906 labeled rows. The final training size is 46,988.

| Indian drainage | Catalog event | Flood cells | Dry controls | Total |
|---|---|---:|---:|---:|
| Krishna–Tungabhadra | DFO 3551, 2009 | 342 | 342 | 684 |
| Godavari | DFO 2940, 2006 | 1,105 | 1,105 | 2,210 |
| Tapi | DFO 2935, 2006 | 904 | 904 | 1,808 |
| Narmada | DFO 2734, 2005 | 585 | 585 | 1,170 |
| Brahmani–Baitarani drainage | DFO 3195, 2007 | 1,517 | 1,517 | 3,034 |

[Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) ·
[HydroBASINS](https://developers.google.com/earth-engine/datasets/catalog/WWF_HydroSHEDS_v1_Basins_hybas_5)

Candidates were screened before external evaluation. The screening uses
georeferenced catalog flood observations, the India boundary and the
specified HydroBASINS drainage mask. Candidate cells need at least two
clear views and 20% clear fraction in the export, at most 10% mapped
permanent water, and distance of at least 50 km from the previous India
training locations. Dry controls lie 2–16 native grid cells from an
eligible flood cell. There is one sample per nominal 250 m label cell.
Where a basin has multiple candidates, the candidate priority favors the
newer screened event. Each final event sample contains equal class counts
and complete values for the 15 predictor families.

Most filtered-out flood cells lacked the soil-texture raster value.
The sample counts and excluded candidate events are recorded in the
outputs. The MODIS raster defines mapped event flood and dry labels.
The 2005–2009 flood records precede some fixed predictor layers, including
2017 land cover. This is a retrospective susceptibility benchmark.

## Scoring and reproduction

The reference is the preceding frozen Extra Trees fit on 38,082 Indian
rows. Both cutoffs are checked or selected using the same three original
India region holdouts. Assam 2020 and 2022 stay together, with Bihar and
Kerala each held out separately. Each full region is withheld from the new
model for diagnostics. The cutoff rule maximizes average flood F1 on the
original three held-out regions, with the higher cutoff breaking ties.
The new model is refitted on all 46,988 India rows and the model hash and
cutoffs are saved before external scoring. The external locations and
labels are identical to the previous four-site benchmark. The result
files include an additional comparison using the same 0.33 cutoff.

Run from the original workspace with the earlier India training and
external benchmark files in place. Earth Engine is used for the source
and predictor extraction commands.

```sh
python work/more_india_events/download_grids.py
python work/more_india_events/prepare.py
python work/more_india_events/sample_more.py
python work/more_india_events/run_more.py lock
python work/more_india_events/run_more.py score
```

The audit bundle includes candidate selection, feature and label tables,
the final sample roster, cutoffs and point-level predictions.
