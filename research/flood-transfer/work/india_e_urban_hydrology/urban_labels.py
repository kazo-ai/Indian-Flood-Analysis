"""Sample conservative flood and dry labels near built-up areas from public imagery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
import sys

import ee
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from urban_sources import EVENTS, HERE, PROJECT

WORK = HERE.parent
sys.path.insert(0, str(WORK / "india_events_round4"))
from sar_labels import grid_for, read_grid, basin_background, labels as radar_labels

SOURCE = HERE / "source"
SAMPLES = HERE / "samples"
LANDCOVER = "ESA/WorldCover/v100"
S2 = "COPERNICUS/S2_SR_HARMONIZED"
STEP = 60 / 111319.49079327358
LAND = ["urban_fraction", "persistent"]
OPTICAL = ["valid_fraction", "flood_fraction", "dry_fraction"]


def urban_context():
    cover = ee.Image(ee.ImageCollection(LANDCOVER).first()).select("Map")
    built = cover.eq(50).toFloat().unmask(0, False)
    urban = built.focalMean(radius=300, kernelType="circle", units="meters").rename(LAND[0])
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0, False)
    return urban.addBands(water.gte(60).rename(LAND[1]))


def optical_index(image):
    scl = image.select("SCL")
    clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
    green = image.select("B3").multiply(0.0001)
    swir = image.select("B11").multiply(0.0001)
    nir = image.select("B8").multiply(0.0001)
    mndwi = green.subtract(swir).divide(green.add(swir).max(0.0002)).rename("water_index")
    return mndwi.addBands(nir.rename("nir")).updateMask(clear).copyProperties(image, ["system:time_start"])


def optical(event, *, events=EVENTS, source=SOURCE):
    city, box, first, last = events[event]
    pool = ee.ImageCollection(S2).filterBounds(ee.Geometry.Rectangle(box))
    start = date.fromisoformat(first)
    pre = pool.filterDate((start - timedelta(days=90)).isoformat(), (start - timedelta(days=5)).isoformat())
    during = pool.filterDate(first, last)
    dates = sorted(set(during.aggregate_array("system:time_start").getInfo()))
    assert dates
    native = ee.Image(during.first()).select("B11").projection()
    previous = pre.map(optical_index)
    before = previous.median().setDefaultProjection(native)
    today = during.map(optical_index).mosaic().setDefaultProjection(native)
    base = before.select("water_index")
    after = today.select("water_index")
    delta = after.subtract(base)
    valid = previous.select("water_index").count().gte(2).And(after.mask())
    wet = (valid.And(base.lte(0.0)).And(after.gte(0.12))
           .And(delta.gte(0.18)).And(today.select("nir").lte(0.18)))
    dry = (valid.And(base.lte(-0.12)).And(after.lte(-0.12))
           .And(delta.abs().lte(0.16)).And(today.select("nir").gte(0.13)))
    bands = ee.Image.cat([valid, wet, dry]).unmask(0, False).rename(OPTICAL).toFloat().setDefaultProjection(native)
    evidence = bands.reduceResolution(ee.Reducer.mean(), maxPixels=128)
    transform, grid = grid_for(box, [STEP, 0, -180, 0, -STEP, 90])
    image = urban_context().addBands(evidence).select(LAND + OPTICAL).toFloat().unmask(0, False)
    data = read_grid(image, grid, LAND + OPTICAL)
    np.savez_compressed(source / f"{event}_optical.npz", **{k: data[k] for k in LAND + OPTICAL})
    meta = dict(city=city, bbox=box, transform=transform, asset=S2, observation_times_ms=dates,
                pre_count=pre.size().getInfo(), label_grid_m=60,
                classification="S2 cloud-screened change in MNDWI and NIR relative to the pre-event median.",
                urban_context_asset=LANDCOVER)
    (source / f"{event}_optical.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(event, "optical grid", data.shape, "valid", np.mean(data["valid_fraction"] >= .8), flush=True)


def vadodara_radar():
    event = "vadodara_2024_urban"
    city, box, first, last = EVENTS[event]
    radar_labels(event, (city, "2024-08-28", box, (73.186, 22.300)), basin_background(),
                 directory=SOURCE, window=(first, last))
    receipt = SOURCE / f"{event}.json"
    if not receipt.exists():
        return
    meta = json.loads(receipt.read_text())
    t = meta["transform"]
    _, grid = grid_for(box, [t[0], 0, -180, 0, t[4], 90])
    image = urban_context().select(LAND).toFloat().unmask(0, False)
    land = read_grid(image, grid, LAND)
    np.savez_compressed(SOURCE / f"{event}_land.npz", **{key: land[key] for key in LAND})


def candidates(event):
    if event == "vadodara_2024_urban" and (SOURCE / f"{event}_land.npz").exists():
        meta = json.loads((SOURCE / f"{event}.json").read_text())
        with np.load(SOURCE / f"{event}.npz") as f, np.load(SOURCE / f"{event}_land.npz") as land:
            valid, wet, dry = (f[k] for k in ("valid_fraction", "new_water_fraction", "dry_fraction"))
            urban, old_water = (land[k] for k in LAND)
        name, nominal_m = "Sentinel-1", 100
    else:
        meta = json.loads((SOURCE / f"{event}_optical.json").read_text())
        with np.load(SOURCE / f"{event}_optical.npz") as f:
            valid, wet, dry = (f[k] for k in OPTICAL)
            urban, old_water = (f[k] for k in LAND)
        name, nominal_m = "Sentinel-2", 60
    okay = (valid >= .8) & (urban >= .12) & (old_water == 0)
    flooded = okay & (wet >= .45)
    distance = distance_transform_edt(~flooded) * nominal_m
    negative = okay & (dry >= .8) & (wet <= .05) & (distance >= 180) & (distance <= 1800)
    print(event, name, "eligible wet/dry", int(flooded.sum()), int(negative.sum()), flush=True)
    return meta, name, nominal_m, flooded, negative, urban


def prepare(event):
    meta, source, resolution, flooded, negative, urban = candidates(event)
    rng = np.random.default_rng(42)
    pos, neg = [], []
    # Match label classes within bands of the built-up fraction before sampling.
    for low, high in ((.12, .3), (.3, .5), (.5, .7), (.7, 1.001)):
        band = (urban >= low) & (urban < high)
        a, b = np.flatnonzero(flooded & band), np.flatnonzero(negative & band)
        n = min(len(a), len(b))
        pos.extend(rng.choice(a, n, replace=False))
        neg.extend(rng.choice(b, n, replace=False))
    picks = rng.choice(len(pos), min(len(pos), 1000), replace=False)
    if len(picks) < 25:
        print(event, "insufficient matched labels", len(picks), flush=True)
        return
    indices = np.r_[np.asarray(neg)[picks], np.asarray(pos)[picks]]
    row, col = np.unravel_index(indices, flooded.shape)
    dx, _, west, _, dy, north = meta["transform"]
    labels = pd.DataFrame({"lon": west + (col + .5) * dx, "lat": north + (row + .5) * dy,
                           "flooded": np.repeat([0, 1], len(picks)), "event": event,
                           "region": EVENTS[event][0], "urban_fraction": urban[row, col],
                           "source_row": row, "source_col": col})
    labels = labels.sort_values(["source_row", "source_col"]).reset_index(drop=True)
    labels.index.name = "rid"
    path = SAMPLES / f"{event}_labels.csv"
    labels.to_csv(path)
    path.with_suffix(".json").write_text(json.dumps(
        dict(city=EVENTS[event][0], method=source, per_class=len(picks), grid_m=resolution,
             rule="Clear same-event observation, permanent water masked, nearby bright/unchanged dry land, "
                  "both classes matched by built-up fraction.", source_metadata=meta), indent=2) + "\n")
    print(event, len(labels), "retained", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "prepare", "base_features"])
    stage = parser.parse_args().stage
    if stage == "extract":
        ee.Initialize(project=PROJECT)
        ee.data.setDeadline(180_000)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(optical, event) for event in ("hyderabad_2020_urban", "chennai_2023_urban")]
            jobs.append(pool.submit(vadodara_radar))
            for job in jobs:
                job.result()
        if not (SOURCE / "vadodara_2024_urban_land.npz").exists():
            optical("vadodara_2024_urban")
    elif stage == "prepare":
        for event in EVENTS:
            prepare(event)
    else:
        from sample_features import sample_event_features

        events = [event for event in EVENTS if (SAMPLES / f"{event}_labels.csv").exists()]
        sample_event_features(events, SAMPLES, workers=6, project=PROJECT)
