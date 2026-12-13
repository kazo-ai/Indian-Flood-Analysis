# Expanded India Extra Trees with recent three-day rainfall

Both Extra Trees variants use the same 38,082 Indian samples, 400 trees,
minimum leaf size 1, square-root feature sampling, balanced class
weights, and seed 42. The baseline uses the established 15 predictor
families. The second adds one event-conditioned predictor in millimeters.

The added feature is the sum of three complete UTC days of ERA5-Land
precipitation immediately before the documented start of the event or
flood imagery window. Daily packed negatives are set to zero and
sampling uses the native ERA5-Land climate grid. A cell needs three valid
days for a value. The 223 missing India values are filled with the active
training partition median by the model's numeric imputer.

[ERA5-Land daily data](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR)

| Event | Flood window starts | Three-day input |
|---|---|---|
| Saurashtra 2015 | June 24, 2015 | June 21–23, 2015 |
| Chennai 2015 | November 10, 2015 | November 7–9, 2015 |
| Kerala 2018 | August 8, 2018 | August 5–7, 2018 |
| Odisha 2020 | May 22, 2020 | May 19–21, 2020 |
| Assam 2020 | June 30, 2020 | June 27–29, 2020 |
| Bihar 2020 | June 30, 2020 | June 27–29, 2020 |
| Assam 2022 | June 16, 2022 | June 13–15, 2022 |
| Sylhet 2022 | June 10, 2022 | June 7–9, 2022 |

Assam, Bihar, and Kerala are the cutoff-selection region holdouts.
Both Assam years are held out together. The new India drainages are also
scored as separate holdouts for diagnosis. Each variant maximizes mean
flood F1 across the same three selection regions with the larger cutoff
breaking a tie. The final cutoffs are 0.33 and 0.30. Both models are
refitted on all India rows and locked with model and input hashes before
applying them outside India.

## External samples

The static model is scored on the four original external rosters.
The rain model is scored on the original Sylhet roster at its locked
cutoff and at the baseline's 0.33 cutoff. The published Sylhet mapping
script defines the start of its Sentinel-1 imagery window. Scores
describe retrospective susceptibility using rainfall before that
window. Inundation labels can come from later images within the window.

The released Laos and Yangon point tables have no event-date column.
The Yeoju polygon archive supplies flood year, and its published
benchmark combines 2006 and 2013 polygons. These three data sources lack
a verified day-level anchor for the released benchmark labels. Their
rainfall rows carry explicit date-unavailable status in the output CSV.

[Sylhet data and mapping code](https://doi.org/10.5281/zenodo.23334392) ·
[Laos point data](https://doi.org/10.17632/vhyykrs5pr.1) ·
[Yangon study and supplement](https://doi.org/10.1016/j.susgeo.2026.100025) ·
[Yeoju study](https://doi.org/10.1080/19475705.2026.2764487)

## Reproduction

Use the preceding India expansion inputs and the prior published
external rosters. Earth Engine is needed to recreate the sampled
rainfall. When using the sampled tables, the training and evaluation run
locally.

```sh
python work/recent_rainfall/sample.py india
python work/recent_rainfall/sample.py sylhet
python work/recent_rainfall/run_recent_rain.py lock
python work/recent_rainfall/run_recent_rain.py score
```

The result files include the cutoff search, frozen-model manifest,
per-region India results, and external scores and predictions. The
baseline scores are verified against the preceding expanded India
model at every external point.
