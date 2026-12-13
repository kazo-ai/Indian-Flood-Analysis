"""Audit Wainganga flood candidates and pair independently supported wet and dry cells."""

from concurrent.futures import ThreadPoolExecutor
import json
import sys

import ee
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from review_krishna import (HERE, WORK, cell_means, complete_predictors, points_for_trial,
                            projected, point_values)

OUT = HERE / "wainganga_label_review"
SOURCE = WORK / "india_events_round4/source/wainganga_2022"
NRSC_BOUNDS = (79.59, 19.58, 80.28, 20.95)
PRIMARY_DATE = "2022-07-19"
MIN_CLEAR = .70
MIN_NEW_WATER = .50
MAX_SEASONAL = .10
MAX_DISTANCE_M = 4000
TERRAIN = {"elevation": 30, "slope": 3, "hand": 6}


def water_index(reflectance):
    green, nir, swir = (reflectance.select(band) for band in ("green", "nir", "swir"))
    total = green.add(swir)
    usable = total.gt(.02).selfMask().rename("valid")
    index = green.subtract(swir).divide(total).updateMask(usable)
    wet = index.gt(.1).And(nir.lt(.15)).And(swir.lt(.09)).rename("wet")
    dry = index.lt(0).And(swir.gte(.07)).rename("dry")
    return usable.addBands([wet, dry])


def landsat(image):
    clear = image.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0))
    bands = image.select(["SR_B3", "SR_B5", "SR_B6"], ["green", "nir", "swir"])
    return water_index(bands.multiply(.0000275).add(-.2).updateMask(clear))


def sentinel2(image):
    scl = image.select("SCL")
    clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
    bands = image.select(["B3", "B8", "B11"], ["green", "nir", "swir"])
    return water_index(bands.multiply(.0001).updateMask(clear))


def optical_checks(bounds):
    groups = [(asset, fn, ee.ImageCollection(asset).filterBounds(bounds)) for asset, fn in (
        ("COPERNICUS/S2_SR_HARMONIZED", sentinel2),
        ("LANDSAT/LC08/C02/T1_L2", landsat), ("LANDSAT/LC09/C02/T1_L2", landsat))]
    before, observations = [], {}
    for asset, classify, collection in groups:
        recent = collection.filterDate("2022-05-15", "2022-07-06")
        if recent.size().getInfo():
            # Keep one observation per date even where several tiles overlap.
            dates = recent.aggregate_array("system:time_start").getInfo()
            days = sorted(set(pd.to_datetime(dates, unit="ms", utc=True).strftime("%Y-%m-%d")))
            before.extend(recent.filterDate(day, ee.Date(day).advance(1, "day")).map(classify).mosaic()
                          for day in days)
        event = collection.filterDate("2022-07-16", "2022-07-23")
        names = event.aggregate_array("system:index").getInfo()
        if names:
            label = "s2" if asset.startswith("COPERNICUS") else asset.split("/")[1].lower()
            times = event.aggregate_array("system:time_start").getInfo()
            days = pd.to_datetime(times, unit="ms", utc=True).strftime("%Y-%m-%d")
            for day in sorted(set(days)):
                subset = event.filterDate(day, ee.Date(day).advance(1, "day"))
                observations[f"{label}_{day}"] = (subset.map(classify).mosaic(),
                                                   [n for n, d in zip(names, days, strict=True) if d == day])
    baseline = ee.ImageCollection.fromImages(before).sum()
    dry_before = baseline.select("dry").gte(2).And(baseline.select("wet").eq(0))
    images, products = {}, {}
    for label, (observed, names) in observations.items():
        images[label] = ee.Image.cat([baseline.select("valid").gte(2).And(observed.select("valid")),
                                      dry_before.And(observed.select("wet")),
                                      dry_before.And(observed.select("dry"))])
        products[label] = names
    return images, products


def angle_clear(img):
    angle = img.select("angle")
    return img.updateMask(angle.gte(30).And(angle.lte(46))).select(["VV", "VH"])


def radar_checks(pool):
    checks = (("2022-07-14", 92), ("2022-07-16", 129))
    images, products = {}, {}
    for day, orbit in checks:
        track = pool.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
        recent = track.filterDate("2022-04-15", "2022-07-06").map(angle_clear)
        event = track.filterDate(day, ee.Date(day).advance(1, "day"))
        baseline_dates = recent.aggregate_array("system:time_start").getInfo()
        if len(set(baseline_dates)) < 3:
            print(f"Orbit {orbit}: only {len(set(baseline_dates))} 2022 baseline acquisitions", flush=True)
            continue
        before = recent.median()
        after = event.map(angle_clear).mosaic()
        valid = recent.select("VV").count().gte(3).And(after.select("VV").mask())
        delta = after.subtract(before)
        wet = (before.select("VV").gte(-15).And(after.select("VV").lte(-16))
               .And(after.select("VH").lte(-21)).And(delta.select("VV").lte(-3))
               .And(delta.select("VH").lte(-1.5)))
        dry = (before.select("VV").gte(-15).And(after.select("VV").gte(-14))
               .And(delta.select("VV").gte(-1)))
        name = f"radar_{day}_orbit{orbit}"
        images[name] = ee.Image.cat([valid, valid.And(wet), valid.And(dry)])
        products[name] = event.aggregate_array("system:index").getInfo()
    return images, products


def seasonal_water(pool):
    track = pool.filter(ee.Filter.eq("relativeOrbitNumber_start", 165))
    annual, acquisitions = [], {}
    for year in range(2017, 2022):
        group = track.filterDate(f"{year}-07-01", f"{year}-08-01")
        timestamps = group.aggregate_array("system:time_start").getInfo()
        dates = sorted(set(pd.to_datetime(timestamps, unit="ms", utc=True).strftime("%Y-%m-%d")))
        assert len(dates) >= 2, (year, dates)
        acquisitions[str(year)] = dates
        dates = [group.filterDate(day, ee.Date(day).advance(1, "day")).map(angle_clear).mosaic()
                 for day in dates]
        collection = ee.ImageCollection.fromImages(dates)
        valid = collection.select("VV").count().gte(2).rename("valid_year")
        dark = collection.map(lambda image: image.select("VV").lte(-16)
                              .And(image.select("VH").lte(-21))).max()
        annual.append(valid.addBands(valid.And(dark).rename("waterlike_year")))
    totals = ee.ImageCollection.fromImages(annual).sum()
    radar_history = totals.select("valid_year").gte(4).rename("radar_history_coverage")
    radar_repeat = radar_history.And(totals.select("waterlike_year").gte(2)).rename("recurrent_radar_water")
    jrc = (ee.ImageCollection("JRC/GSW1_4/MonthlyHistory")
           .filter(ee.Filter.eq("month", 7)).filterDate("1984-01-01", "2022-01-01").select("water"))
    counts = jrc.map(lambda im: im.eq(2).rename("wet").addBands(im.gt(0).rename("seen"))).sum()
    covered = counts.select("seen").gte(5).rename("jrc_history_coverage")
    recurrent = covered.And(counts.select("wet").divide(counts.select("seen").max(1)).gte(.20))
    permanent = (ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
                 .gte(80).unmask(0, sameFootprint=False))
    columns = ["radar_history_coverage", "recurrent_radar_water", "jrc_history_coverage",
               "recurrent_jrc_water", "permanent_water", "any_recurring_water"]
    bands = ee.Image.cat([radar_history, radar_repeat, covered, recurrent, permanent,
                         radar_repeat.unmask(0).Or(recurrent.unmask(0)).Or(permanent)])
    return bands.rename(columns).unmask(0, sameFootprint=False).toFloat(), columns, acquisitions


def official_fractions(points, transform):
    with Image.open(OUT / "nrsc_hi.png") as tile:
        pixels = np.asarray(tile.convert("RGBA"))
    height, width, _ = pixels.shape
    assert (height, width) == (4096, 2048)
    flood = np.all(pixels == np.array([0, 255, 255, 255]), axis=2)
    left, bottom, right, top = NRSC_BOUNDS
    xs = left + (np.arange(width) + .5) * (right - left) / width
    ys = top - (np.arange(height) + .5) * (top - bottom) / height
    dx, _, _, _, dy, _ = transform
    fractions = []
    for _, lon, lat in points[["lon", "lat"]].itertuples():
        in_lon = np.abs(xs - lon) <= dx / 2
        in_lat = np.abs(ys - lat) <= -dy / 2
        fractions.append(float(flood[np.ix_(in_lat, in_lon)].mean()) if in_lon.any() and in_lat.any() else np.nan)
    return pd.Series(fractions, index=points.index, name="nrsc_flood_fraction")


def evidence(points, transform):
    padded = .06
    bounds = ee.Geometry.Rectangle([float(points.lon.min() - padded), float(points.lat.min() - padded),
                                    float(points.lon.max() + padded), float(points.lat.max() + padded)])
    pool = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(bounds)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    with ThreadPoolExecutor(max_workers=3) as workers:
        optical = workers.submit(optical_checks, bounds)
        radar = workers.submit(radar_checks, pool)
        history = workers.submit(seasonal_water, pool)
        optical_images, optical_ids = optical.result()
        radar_images, radar_ids = radar.result()
        history_image, history_columns, history_dates = history.result()
        acquisitions = optical_ids | radar_ids
        event_images = optical_images | radar_images
        columns = [f"{name}_{field}" for name in event_images for field in ("clear", "new_water", "dry")]
        stacked = ee.Image.cat(list(event_images.values())).rename(columns).unmask(0, sameFootprint=False).toFloat()
        event = workers.submit(cell_means, points, stacked, columns, transform)
        seasonal = workers.submit(cell_means, points, history_image, history_columns, transform)
        seasonal_table = seasonal.result()
        seasonal_table.to_csv(OUT / "historical_water_audit.csv")
        observed = event.result().join(seasonal_table)
    return observed, acquisitions, history_dates


def audit():
    points = (pd.read_csv(HERE / "additional_india_flood_candidates.csv")
              .query("event == 'wainganga_2022'").set_index("scan_rid"))
    assert len(points) == 317 and points.index.is_unique
    meta = json.loads(SOURCE.with_suffix(".json").read_text())
    transform = meta["transform"]
    observed, acquisitions, history_dates = evidence(points, transform)
    audit = points.join(observed).join(official_fractions(points, transform))
    with np.load(SOURCE.with_suffix(".npz")) as grid:
        locations = (audit.source_row, audit.source_col)
        audit["primary_clear_fraction"] = grid["valid_fraction"][locations]
        audit["primary_new_water_fraction"] = grid["new_water_fraction"][locations]
        assert audit.primary_clear_fraction.ge(.80).all() and audit.primary_new_water_fraction.ge(.50).all()
    independent = pd.DataFrame({name: audit[f"{name}_clear"].ge(MIN_CLEAR)
                                & audit[f"{name}_new_water"].ge(MIN_NEW_WATER) for name in acquisitions})
    audit["positive_acquisitions"] = independent.apply(lambda row: ";".join(row.index[row]), axis=1)
    audit["independent_flood_support"] = independent.any(axis=1)
    audit["official_flood_support"] = audit.nrsc_flood_fraction.ge(MIN_NEW_WATER)
    audit["low_recurrence"] = audit.radar_history_coverage.ge(.80) & audit.any_recurring_water.le(MAX_SEASONAL)
    audit["usable_flood_label"] = (audit.independent_flood_support | audit.official_flood_support) & audit.low_recurrence
    audit.to_csv(OUT / "flood_label_review.csv")
    summary = dict(candidates=len(audit), primary_sar_date=PRIMARY_DATE,
                   original_sar_products=meta["post_images"], independent_acquisitions=acquisitions,
                   historical_radar_days=history_dates, minimum_clear_fraction=MIN_CLEAR,
                   minimum_new_water_fraction=MIN_NEW_WATER, maximum_recurring_water_fraction=MAX_SEASONAL,
                   independent_image_support=int(audit.independent_flood_support.sum()),
                   official_map_support=int(audit.official_flood_support.sum()),
                   sufficient_seasonal_history=int(audit.radar_history_coverage.ge(.80).sum()),
                   low_recurrence=int(audit.low_recurrence.sum()),
                   supported_low_recurrence=int(audit.usable_flood_label.sum()),
                   per_observation_support=independent.sum().to_dict())
    (OUT / "review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def dry_candidates(flood, transform):
    with np.load(SOURCE.with_suffix(".npz")) as grid:
        geography = (grid["in_india"] == 1) & (grid["main_basin"] == 4050027780)
        observed = geography & (grid["valid_fraction"] >= .80)
        wet = observed & (grid["new_water_fraction"] >= .50)
        distance = distance_transform_edt(~wet)
        dry = observed & (grid["dry_fraction"] >= .80) & (grid["new_water_fraction"] < .05)
        row, col = np.nonzero(dry & (distance >= 5) & (distance <= 40))
        dry_fraction = grid["dry_fraction"][row, col]
        radar_clear = grid["valid_fraction"][row, col]
        new_water = grid["new_water_fraction"][row, col]
    dx, _, west, _, dy, north = transform
    points = pd.DataFrame(dict(source_row=row, source_col=col, lon=west + (col + .5) * dx,
                               lat=north + (row + .5) * dy, primary_dry_fraction=dry_fraction,
                               primary_clear_fraction=radar_clear, primary_new_water_fraction=new_water))
    nearby = cKDTree(projected(flood)).query(projected(points))[0] <= MAX_DISTANCE_M
    pool = points.loc[nearby].copy()
    training = points_for_trial("india")
    assert len(training) == 150_000
    distance = cKDTree(projected(training)).query(projected(pool))[0]
    return pool.loc[distance >= 50].rename_axis("rid")


def consistent_terrain(flood, dry):
    geographic = np.linalg.norm(projected(flood)[:, None, :] - projected(dry)[None, :, :], axis=2)
    allowed = geographic <= MAX_DISTANCE_M
    cost = geographic / MAX_DISTANCE_M
    for feature, tolerance in TERRAIN.items():
        difference = np.abs(flood[feature].to_numpy()[:, None] - dry[feature].to_numpy())
        allowed &= difference <= tolerance
        cost += difference / tolerance
    return geographic, np.where(allowed, cost, np.inf)


def build_pairs():
    audit = pd.read_csv(OUT / "flood_label_review.csv", index_col="scan_rid")
    flood = audit.loc[audit.usable_flood_label].copy()
    summary_path = OUT / "review_summary.json"
    summary = json.loads(summary_path.read_text())
    if flood.empty:
        summary.update(matched_pairs=0, matched_rows=0, dry_candidates=0)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print("No flood labels passed the review. Usable pairs: 0.", flush=True)
        return

    transform = json.loads(SOURCE.with_suffix(".json").read_text())["transform"]
    pool = dry_candidates(flood, transform)
    print(f"Reviewing {len(pool)} nearby dry radar cells for {len(flood)} flood candidates", flush=True)
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    hand = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").rename("hand")
    terrain = dem.addBands([ee.Terrain.slope(dem), hand])
    groups = [pool.iloc[start:start + 1100] for start in range(0, len(pool), 1100)]
    with ThreadPoolExecutor(max_workers=3) as worker:
        jobs = [worker.submit(point_values, terrain, dem.projection(), list(TERRAIN), group) for group in groups]
        samples = pd.concat([job.result() for job in jobs]) if jobs else pd.DataFrame(columns=TERRAIN)
    pool = pool.join(samples)
    _, cost = consistent_terrain(flood, pool)
    candidate_set = pool.loc[np.isfinite(cost).any(axis=0)].drop(columns=list(TERRAIN))
    print(f"{len(candidate_set)} dry cells fit terrain and distance limits", flush=True)
    if candidate_set.empty:
        summary.update(matched_pairs=0, matched_rows=0, dry_candidates=len(pool), terrain_compatible_dry=0)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        return
    candidate_set["nrsc_flood_fraction"] = official_fractions(candidate_set, transform)
    candidate_set = candidate_set.loc[~candidate_set.nrsc_flood_fraction.gt(0)]
    groups = [candidate_set.iloc[start:start + 1000] for start in range(0, len(candidate_set), 1000)]
    with ThreadPoolExecutor(max_workers=2) as worker:
        dry_features = pd.concat(list(worker.map(complete_predictors, groups)))
    dry = candidate_set.join(dry_features, how="inner")
    dry.to_csv(OUT / "eligible_dry_sample_pool.csv")
    summary.update(dry_candidates=len(pool), terrain_compatible_dry=len(candidate_set), dry_with_all_predictors=len(dry))
    assign_pairs(flood, dry, summary, summary_path)


def assign_pairs(flood, dry, summary, summary_path):
    distance, cost = consistent_terrain(flood, dry)
    unmatched = np.full((len(flood), len(flood)), 1000.0)
    fi, di = linear_sum_assignment(np.hstack([cost, unmatched]))
    assigned = di < len(dry)
    fi, di = fi[assigned], di[assigned]
    flood_out = flood.iloc[fi].copy().assign(pair_id=np.arange(1, len(fi) + 1),
                                            pair_distance_m=distance[fi, di])
    dry_out = dry.iloc[di].copy().assign(pair_id=flood_out.pair_id.to_numpy(),
                                       pair_distance_m=distance[fi, di], flooded=0, event="wainganga_2022",
                                       date=PRIMARY_DATE, source="COPERNICUS/S1_GRD")
    pairs = pd.concat([flood_out.rename_axis("audit_rid").reset_index(),
                       dry_out.rename_axis("audit_rid").reset_index()], ignore_index=True)
    pairs = pairs.sort_values(["pair_id", "flooded"], ascending=[True, False])
    predictors_used = json.loads((WORK / "river_predictor_trial/results/india_model_lock.json")
                                 .read_text())["models"]["add"]["columns"]
    assert np.isfinite(pairs[predictors_used].to_numpy()).all()
    assert not pairs.duplicated(["lon", "lat"]).any()
    assert len(pairs) == 2 * len(fi) and pairs.groupby("pair_id").flooded.sum().eq(1).all()
    assert np.isfinite(cost[fi, di]).all()
    training = points_for_trial("india")
    training_coords = set(zip(training.lon.round(7), training.lat.round(7)))
    assert not any(xy in training_coords for xy in zip(pairs.lon.round(7), pairs.lat.round(7)))
    pairs.to_csv(OUT / "matched_wainganga_samples.csv", index=False)
    summary.update(matched_pairs=len(fi), matched_rows=len(pairs), matched_independent_images=int(flood_out.independent_flood_support.sum()),
                   matched_with_zero_detected_recurrence=int(flood_out.any_recurring_water.eq(0).sum()),
                   max_match_distance_m=MAX_DISTANCE_M, match_terrain_tolerances=TERRAIN)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Matched {len(fi)} flood/dry pairs using {len(dry)} complete dry rows", flush=True)


def crosscheck_dry():
    audit = pd.read_csv(OUT / "flood_label_review.csv", index_col="scan_rid")
    flood = audit.loc[audit.usable_flood_label]
    dry = pd.read_csv(OUT / "eligible_dry_sample_pool.csv", index_col="rid")
    summary_path = OUT / "review_summary.json"
    summary = json.loads(summary_path.read_text())
    transform = json.loads(SOURCE.with_suffix(".json").read_text())["transform"]
    _, cost = consistent_terrain(flood, dry)
    # Check shortlist coverage against the full assignment.
    ordered = np.argsort(cost, axis=1)[:, :24]
    allowed = np.isfinite(np.take_along_axis(cost, ordered, axis=1))
    shortlist = dry.iloc[np.unique(ordered[allowed])]
    rectangle = ee.Geometry.Rectangle([float(shortlist.lon.min() - .05), float(shortlist.lat.min() - .05),
                                       float(shortlist.lon.max() + .05), float(shortlist.lat.max() + .05)])
    radar = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(rectangle)
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.eq("relativeOrbitNumber_start", 92))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    images, _ = radar_checks(radar)
    name = "radar_2022-07-14_orbit92"
    columns = [f"{name}_{field}" for field in ("clear", "new_water", "dry")]
    observed = cell_means(shortlist, images[name].rename(columns).unmask(0, sameFootprint=False), columns, transform)
    shortlist = shortlist.join(observed)
    supported = shortlist.loc[shortlist[columns[2]].ge(.70) & shortlist[columns[1]].lt(.05)]
    print(f"{len(supported)} of {len(shortlist)} shortlisted controls pass the 14 July dry check", flush=True)
    summary.update(dry_controls_crosschecked=len(shortlist), dry_controls_supported_on_both_dates=len(supported))
    assign_pairs(flood, supported, summary, summary_path)


if __name__ == "__main__":
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    if sys.argv[1:] == ["pairs"]:
        build_pairs()
    elif sys.argv[1:] == ["crosscheck-dry"]:
        crosscheck_dry()
    else:
        audit()
