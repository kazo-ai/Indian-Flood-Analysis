# Dated Yangon flood transfer from India

This study pairs the three days before each satellite observation with
recent precipitation and modeled river discharge. The matched models
train on the same 68,082 locations from 21 dated Indian radar events in
13 states. The earlier 150,000-row static model is a separate frozen
reference. All model fitting, feature selection, and cutoff selection
use India data alone.

| Yangon observation | UTC date | Labels | Flood cells | Dry or unmapped-flood controls |
| --- | --- | --- | ---: | ---: |
| Yangon West | 2015-08-15 | Copernicus EMSR130 flood polygons | 750 | 750 |
| Hlegu | 2023-10-08 | Same-track Sentinel-1 change detection | 750 | 750 |
| Taikkyi | 2024-07-30 | Same-track Sentinel-1 change detection | 750 | 750 |
| Htantabin | 2026-08-20 | Same-track Sentinel-1 change detection | 750 | 750 |
| Eastern Hlegu | 2026-09-05 | Same-track Sentinel-1 change detection | 259 | 259 |

Only locations inside the mapped Yangon administrative region were
sampled. The raster grid is nominally 100 m and each label is thinned
to one cell per three-by-three block before balancing the classes.
Nearby controls lie roughly 0.5–4 km from mapped flood. The official
2015 delineation excludes reference-water polygons and removes the
one-cell flood edge. Its controls are nearby cells without mapped
flood inside the area of interest. The Yangon East map was screened,
but no qualifying flooded pixels remained inside the region mask after
the control and flood-edge rules. The other dates use radar evidence
with at least 80% usable coverage. Wet cells have at least 50% new
water. Dry cells have at least 80% stable land. Radar change can miss
flooding beneath vegetation and buildings and can confuse changes in
agricultural surface water with inundation. This is a retrospective
benchmark on sampled locations. The earlier 250-point Yangon roster
has different locations, labels, and class balance.

[Copernicus EMSR130](https://mapping.emergency.copernicus.eu/activations/EMSR130/) ·
[IFRC 2023 flood account](https://themimu.info/sites/themimu.info/files/documents/Report_DREF_Final_Report_-_Myanmar_Flood_2023_IFRC.pdf#page=2) ·
[IFRC 2024 flood account](https://themimu.info/sites/themimu.info/files/documents/Report_DREF_operation_-_Myanmar_Flood_2024_IFRC.pdf#page=3) ·
[August 2026 Yangon radar account](https://github.com/geonet-myanmar/myanmar-flood-20260820) ·
[September 2026 Bago and Yangon radar account](https://github.com/geonet-myanmar/bago-flood-20260906)

The rainfall input sums ERA5-Land precipitation for the three complete
UTC calendar days before the satellite observation date. This avoids
including rainfall after a radar acquisition within the day. The
river input takes the maximum daily mean GEOGLOWS discharge over the
same three dates and divides it by that reach's 1981–2010 95th-percentile
daily discharge, followed by log1p. The river matching rule chooses
the largest upstream drainage area among GEOGLOWS stream lines within
5 km of each predeclared event anchor. Each date and area receives one
discharge input. It represents event-wide modeled river conditions.
No common observed water-level or tide-gauge series was available for
all five dates. The flow input represents modeled discharge in m³/s
before normalization, while water level and tide would need separate
inputs and validation.

[ERA5-Land Daily Aggregated](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR) ·
[GEOGLOWS Version 2 data](https://registry.opendata.aws/geoglows-v2/)

The matched models test the existing 17 static predictors, those
predictors plus rain, and those predictors plus rain and discharge.
Four India folds hold out entire states. Mean event ROC-AUC ranks the
variants. The threshold maximizes mean flood F1 across the India
event predictions and uses the higher threshold to break a tie. The
three fitted models are locked before scoring the Yangon labels.
The Yangon results report pooled scores and averages over dates.

## Results

| India-trained model | Cutoff | Yangon accuracy | ROC-AUC | Flood F1 | Floods caught | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen 150k static reference | 0.24 | 61.37% | 0.7303 | 0.7201 | 3,239 | 2,498 |
| Dated subset, static | 0.30 | 62.15% | 0.7414 | 0.7234 | 3,226 | 2,434 |
| Dated subset with rain | 0.35 | 63.84% | 0.7471 | 0.7318 | 3,215 | 2,313 |
| Dated subset with rain and river flow | 0.32 | 63.06% | 0.7388 | 0.7277 | 3,217 | 2,366 |

The rainfall and discharge model won the India ranking with mean event
ROC-AUC of 0.8402. The static and rain-only variants scored 0.8300 and
0.8353. Yangon accuracy at the shared 0.30 India static cutoff was
62.15%, 62.40%, and 62.30% for the three dated variants. The locked
cutoff therefore accounts for most of the pooled accuracy gain from
rainfall. Each variant is evaluated on 3,259 flooded and 3,259 control
cells. The full 150k static reference has a larger training set than
the three matched variants.

## Reproduction

Restore the original workspace with the frozen 17-predictor and 150k
India inputs. Run the first command with Earth Engine access. The
source archives and boundary are identified by the event receipts.

```sh
python work/dated_yangon/retrieve_yangon_radar.py
python work/dated_yangon/prepare_india.py
python work/dated_yangon/prepare_yangon.py
python work/dated_yangon/sample_static.py
python work/dated_yangon/sample_dynamic.py india
python work/dated_yangon/sample_dynamic.py yangon
python work/dated_yangon/run_dated.py lock
python work/dated_yangon/run_dated.py score
python work/dated_yangon/verify_dated.py
```
