"""Cross-check MODIS flood locations against Landsat and pair nearby dry cells."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import ee
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_rivers import COLUMNS as RIVER_COLUMNS, build_layers, points_for_trial
from extract_common import ALL, extra_predictors, point_values, predictors

SOURCE = WORK / "more_india_events" / "source" / "krishna_2009"
INPUT = HERE / "additional_india_flood_candidates.csv"
OUT = HERE / "krishna_label_review"
ASSETS = ("LANDSAT/LT05/C02/T1_L2", "LANDSAT/LE07/C02/T1_L2")
PRE_START = "2009-09-09"
PRE_END = "2009-09-27"
EVENT_START = "2009-10-01"
EVENT_END = "2009-10-13"
EVIDENCE = ["paired_clear", "new_water", "stable_dry"]
ANALYSIS_CRS = "EPSG:32644"
ANALYSIS_SCALE = 30


def classify_water(image):
    qa = image.select("QA_PIXEL")
    clear = qa.bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0))
    reflectance = image.select(["SR_B2", "SR_B4", "SR_B5"], ["green", "nir", "swir"])
    reflectance = reflectance.multiply(0.0000275).add(-0.2).updateMask(clear)
    green, nir, swir = (reflectance.select(band) for band in ["green", "nir", "swir"])
    total = green.add(swir)
    usable = clear.updateMask(total.gt(0.02)).rename("clear")
    mndwi = green.subtract(swir).divide(total).updateMask(usable)
    wet = mndwi.gt(0.1).And(nir.lt(0.15)).And(swir.lt(0.09)).rename("wet")
    dry = mndwi.lt(0).And(swir.gte(0.07)).rename("dry")
    return usable.addBands([wet, dry]).copyProperties(image, ["system:time_start"])


def evidence_images(bounds):
    collection = ee.ImageCollection(ASSETS[0]).merge(ee.ImageCollection(ASSETS[1])).filterBounds(bounds)
    before = collection.filterDate(PRE_START, PRE_END)
    event = collection.filterDate(EVENT_START, EVENT_END)

    def daily_images(group):
        timestamps = group.aggregate_array("system:time_start").getInfo()
        days = sorted(set(pd.to_datetime(timestamps, unit="ms", utc=True).strftime("%Y-%m-%d")))
        return {day: group.filterDate(day, ee.Date(day).advance(1, "day")).map(classify_water).mosaic()
                for day in days}

    before_days = daily_images(before)
    event_days = daily_images(event)
    evidence_before = ee.ImageCollection.fromImages(list(before_days.values())).sum()
    clear_before = evidence_before.select("clear").gte(2)
    dry_before = evidence_before.select("dry").gte(2).And(evidence_before.select("wet").eq(0))
    paired = {}
    for day, observed in event_days.items():
        clear = clear_before.And(observed.select("clear")).rename(EVIDENCE[0])
        wet = dry_before.And(observed.select("wet")).rename(EVIDENCE[1])
        dry = dry_before.And(observed.select("dry")).rename(EVIDENCE[2])
        paired[day] = clear.addBands([wet, dry]).unmask(0, sameFootprint=False).toFloat()
    assert paired
    scenes = before.merge(event).sort("system:time_start")
    metadata = dict(pre_days=list(before_days), event_days=list(event_days),
                    landsat_products=scenes.aggregate_array("LANDSAT_PRODUCT_ID").getInfo(),
                    cloud_filter="QA_PIXEL bits 0–5 clear, QA_RADSAT zero, green + SWIR > 0.02",
                    water="MNDWI > 0.10, NIR < 0.15, and SWIR < 0.09",
                    dry="MNDWI < 0 and SWIR >= 0.07",
                    baseline="At least two distinct dry Landsat dates, with no pre-event water detection at that pixel",
                    analysis_scale_m=ANALYSIS_SCALE, analysis_crs=ANALYSIS_CRS)
    return paired, metadata


def cell_means(points, image, columns, transform):
    dx, _, _, _, dy, _ = transform
    region = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle([lon - dx / 2, lat + dy / 2, lon + dx / 2, lat - dy / 2],
                                         proj="EPSG:4326", geodesic=False), {"rid": int(rid)})
        for rid, lon, lat in points[["lon", "lat"]].itertuples()
    ])
    reduced = image.reduceRegions(collection=region, reducer=ee.Reducer.mean(),
                                  scale=ANALYSIS_SCALE, crs=ANALYSIS_CRS, tileScale=4)
    values = ee.data.computeFeatures({"expression": reduced.map(lambda f: ee.Feature(None, f.toDictionary())),
                                     "pageSize": len(points), "fileFormat": "PANDAS_DATAFRAME"})
    values = values.set_index(values.pop("rid").astype(int)).reindex(points.index)
    assert values.index.is_unique and values[columns].notna().all().all()
    return values[columns]


def check_cells(points, images, transform):
    stacked = ee.Image.cat([image.rename([f"{day}_{name}" for name in EVIDENCE])
                            for day, image in images.items()])
    columns = [f"{day}_{name}" for day in images for name in EVIDENCE]
    values = cell_means(points, stacked, columns, transform)
    assert values.ge(0).all().all() and values.le(1).all().all()
    return values


def historical_water(points, transform):
    history = (ee.ImageCollection("JRC/GSW1_4/MonthlyHistory").filterDate("1984-01-01", "2009-01-01")
               .filter(ee.Filter.eq("month", 10)).select("water"))
    counts = history.map(lambda img: img.eq(2).rename("water_octobers")
                         .addBands(img.gt(0).rename("observed_octobers"))).sum()
    observed = counts.select("observed_octobers")
    water = counts.select("water_octobers")
    covered = observed.gte(5).rename("history_coverage_fraction")
    recurring = covered.And(water.divide(observed.max(1)).gte(.20)).rename("recurring_water_fraction")
    columns = ["water_octobers", "observed_octobers", "history_coverage_fraction", "recurring_water_fraction"]
    return cell_means(points, counts.addBands([covered, recurring]).unmask(0, sameFootprint=False), columns, transform)


def flood_review(points, observed, event_days):
    review = points.join(observed)
    strong = [(review[f"{day}_paired_clear"].ge(.70) & review[f"{day}_new_water"].ge(.50))
              for day in event_days]
    review["support_date"] = ""
    for day, supported in zip(reversed(event_days), reversed(strong), strict=True):
        review.loc[supported, "support_date"] = day
    clear = review[[f"{day}_paired_clear" for day in event_days]].max(axis=1).ge(.70)
    review["review_status"] = np.select(
        [review.support_date.eq("2009-10-04"), review.support_date.ne(""), clear],
        ["supported_4_october", "supported_after_4_october", "no_strong_water_change_on_clear_dates"],
        default="insufficient_clear_coverage",
    )
    return review


def projected(points):
    transformer = Transformer.from_crs("EPSG:4326", ANALYSIS_CRS, always_xy=True)
    return np.column_stack(transformer.transform(points.lon.to_numpy(), points.lat.to_numpy()))


def dry_pool(supported, transform):
    with np.load(SOURCE.with_suffix(".npz")) as grid:
        geography = (grid["in_india"] == 1) & (grid["main_basin"] == 4050027940)
        eligible = (geography & (grid["clear_views"] >= 2) & (grid["clear_perc"] >= .20)
                    & (grid["permanent_fraction"] >= 0) & (grid["permanent_fraction"] <= .10))
        distance = distance_transform_edt(~(grid["flooded"] == 1))
        row, col = np.nonzero(eligible & (grid["flooded"] == 0) & (distance >= 2) & (distance <= 16))
    dx, _, west, _, dy, north = transform
    points = pd.DataFrame(dict(source_row=row, source_col=col, lon=west + (col + .5) * dx,
                               lat=north + (row + .5) * dy))
    nearest_flood_m = cKDTree(projected(supported)).query(projected(points))[0]
    near = points.loc[nearest_flood_m <= 4000].copy()
    training = points_for_trial("india")
    assert len(training) == 150_000
    nearest_train_m = cKDTree(projected(training)).query(projected(near))[0]
    return near.loc[nearest_train_m >= 125].rename_axis("rid")


def complete_predictors(points):
    base, projection = predictors()
    image = base.addBands(extra_predictors()).select(ALL)
    common = point_values(image, projection, ALL, points)
    rivers, river_grid = build_layers()
    values = common.join(point_values(rivers, river_grid, RIVER_COLUMNS, points)).reindex(points.index)
    values["aspect_east"] = np.sin(np.deg2rad(values.aspect))
    values["aspect_north"] = np.cos(np.deg2rad(values.aspect))
    lock = json.loads((WORK / "river_predictor_trial/results/india_model_lock.json").read_text())
    columns = lock["models"]["add"]["columns"]
    return values[columns].dropna()


def match_dry(supported, pool):
    event_days = sorted(supported.support_date.unique())
    evidence = pool[[f"{day}_stable_dry" for day in event_days]].max(axis=1).ge(.70)
    evidence &= pool.filter(regex=r"_new_water$").max(axis=1).lt(.05)
    dry = pool.loc[evidence].copy()
    print(f"Observed dry candidates: {len(dry)} of {len(pool)} screened", flush=True)
    if dry.empty:
        return pd.DataFrame(), 0, 0
    values = complete_predictors(dry)
    dry = dry.join(values, how="inner")
    if dry.empty:
        return pd.DataFrame(), int(evidence.sum()), 0
    distance = np.linalg.norm(projected(supported)[:, None, :] - projected(dry)[None, :, :], axis=2)
    elev = np.abs(supported.elevation.to_numpy()[:, None] - dry.elevation.to_numpy())
    slope = np.abs(supported.slope.to_numpy()[:, None] - dry.slope.to_numpy())
    hand = np.abs(supported.hand.to_numpy()[:, None] - dry.hand.to_numpy())
    dry_on_date = np.vstack([dry[f"{day}_stable_dry"].to_numpy() >= .70 for day in supported.support_date])
    allowed = dry_on_date & (distance <= 4000) & (elev <= 30) & (slope <= 3) & (hand <= 6)
    cost = distance / 4000 + elev / 30 + slope / 3 + hand / 6
    unmatched = np.full((len(supported), len(supported)), 100.0)
    assignment = np.hstack([np.where(allowed, cost, np.inf), unmatched])
    flood_idx, dry_idx = linear_sum_assignment(assignment)
    chosen = dry_idx < len(dry)
    fi, di = flood_idx[chosen], dry_idx[chosen]
    if len(fi) == 0:
        return pd.DataFrame(), int(evidence.sum()), len(dry)
    wet_rows = supported.iloc[fi].copy().assign(pair_id=np.arange(1, len(fi) + 1))
    dry_rows = dry.iloc[di].copy().assign(pair_id=wet_rows.pair_id.to_numpy(), flooded=0,
                                         event="krishna_2009", date="2009-09-25 to 2009-10-12",
                                         source="GLOBAL_FLOOD_DB/MODIS_EVENTS/V1",
                                         support_date=wet_rows.support_date.to_numpy(),
                                         review_status="dry_on_matching_date")
    pairs = pd.concat([wet_rows.rename_axis("audit_rid").reset_index(),
                       dry_rows.rename_axis("audit_rid").reset_index()], ignore_index=True)
    pairs["pair_distance_m"] = pairs.pair_id.map(dict(zip(wet_rows.pair_id, distance[fi, di], strict=True)))
    assert pairs.groupby("pair_id").flooded.agg(lambda labels: sorted(labels) == [0, 1]).all()
    assert len(pairs) == 2 * len(fi) and not pairs.duplicated(["lon", "lat"]).any()
    return pairs.sort_values(["pair_id", "flooded"], ascending=[True, False]), int(evidence.sum()), len(dry)


def main():
    OUT.mkdir(exist_ok=True)
    meta = json.loads(SOURCE.with_suffix(".json").read_text())
    points = pd.read_csv(INPUT).query("event == 'krishna_2009'").set_index("scan_rid")
    assert len(points) == 81 and points.index.is_unique
    pad = .08
    bounds = ee.Geometry.Rectangle([points.lon.min() - pad, points.lat.min() - pad,
                                    points.lon.max() + pad, points.lat.max() + pad])
    images, metadata = evidence_images(bounds)
    observed = check_cells(points, images, meta["transform"])
    review = flood_review(points, observed, metadata["event_days"])
    summary = dict(examined_flood_candidates=len(review), statuses=review.review_status.value_counts().to_dict(),
                   paired_clear_minimum=.70, newly_wet_minimum=.50, **metadata)
    supported = review.loc[review.support_date.ne("")]
    if not supported.empty:
        history = historical_water(supported, meta["transform"])
        review = review.join(history)
        supported = review.loc[supported.index]
        print(history.to_string(), flush=True)
        dry = dry_pool(supported, meta["transform"])
        print(f"Checking {len(dry)} nearby dry candidates", flush=True)
        with ThreadPoolExecutor(max_workers=2) as worker:
            chunks = [dry.iloc[start:start + 350] for start in range(0, len(dry), 350)]
            futures = [worker.submit(check_cells, chunk, images, meta["transform"]) for chunk in chunks]
            observed_dry = pd.concat([future.result() for future in futures])
        dry = dry.join(observed_dry)
        pairs, dry_confirmed, dry_complete = match_dry(supported, dry)
        dry.to_csv(OUT / "dry_label_review.csv")
        pairs.to_csv(OUT / "matched_krishna_samples.csv", index=False)
        summary.update(dry_candidates=len(dry), dry_supported_on_available_event_dates=dry_confirmed,
                       dry_with_complete_predictors=dry_complete, pairs=len(pairs) // 2,
                       matched_rows=len(pairs), matching_distance_max_m=4000,
                       matching_max_differences=dict(elevation_m=30, slope_deg=3, HAND_m=6),
                       october_history="JRC MonthlyHistory, 1984–2008. Recurrence means water on at least 20% of observed Octobers, at pixels with at least five observed Octobers.",
                       historical_water=history.reset_index().to_dict("records"))
    review.to_csv(OUT / "flood_label_review.csv")
    (OUT / "review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    main()
