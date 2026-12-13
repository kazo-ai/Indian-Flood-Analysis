"""Derive conservative flood/dry cells from documented Indian Sentinel-1 events."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import ee
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
sys.path.insert(0, str(HERE.parent / "india_basin_expansion"))
from download_labels import basin_background, grid_for

ASSET = "COPERNICUS/S1_GRD"
# The centers lie within the documented inundation reaches, in longitude and latitude.
SAR_EVENTS = {
    "barak_2022": ("Barak Valley", "2022-05-22", (92.38, 24.46, 93.18, 25.16), (92.796, 24.836)),
    "tripura_2024": ("Gomati–Tripura reach", "2024-08-23", (91.18, 23.16, 91.96, 23.98), (91.494, 23.532)),
    "wainganga_2022": ("Wainganga reach", "2022-07-17", (79.61, 19.59, 80.57, 20.93), (80.017, 20.230)),
}
NATIVE_STEP = 0.0008983152841195216


def read_tile(image, grid, columns, x, y, width, height):
    affine = grid["affineTransform"]
    request_grid = {
        **grid,
        "dimensions": {"width": width, "height": height},
        "affineTransform": {**affine, "translateX": affine["translateX"] + x * affine["scaleX"],
                            "translateY": affine["translateY"] + y * affine["scaleY"]},
    }
    try:
        return ee.data.computePixels({
            "expression": image, "grid": request_grid, "bandIds": columns, "fileFormat": "NUMPY_NDARRAY",
        })
    except ee.EEException as error:
        if "memory limit" not in str(error) or min(width, height) < 64:
            raise
        w, h = width // 2, height // 2
        upper = [read_tile(image, grid, columns, x, y, w, h),
                 read_tile(image, grid, columns, x + w, y, width - w, h)]
        lower = [read_tile(image, grid, columns, x, y + h, w, height - h),
                 read_tile(image, grid, columns, x + w, y + h, width - w, height - h)]
        return np.concatenate([np.concatenate(upper, axis=1), np.concatenate(lower, axis=1)])


def read_grid(image, grid, columns):
    width, height = grid["dimensions"]["width"], grid["dimensions"]["height"]
    steps = 224
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [[pool.submit(read_tile, image, grid, columns, x, y,
                             min(steps, width - x), min(steps, height - y))
                 for x in range(0, width, steps)] for y in range(0, height, steps)]
        return np.concatenate([np.concatenate([tile.result() for tile in row], axis=1) for row in rows])


def iso_timestamp(millis):
    return datetime.fromtimestamp(millis / 1000, timezone.utc).date().isoformat()


def labels(event, spec, boundaries, *, directory=SOURCE, window=None, boundary_band="in_india", nominal_scale_m=100):
    name, reported, bounds, xy = spec
    out = directory / f"{event}.npz"
    receipt = directory / f"{event}.json"
    if out.exists() and receipt.exists():
        return
    target = date.fromisoformat(reported)
    center = ee.Geometry.Point(xy)
    box = ee.Geometry.Rectangle(bounds)
    pool = (ee.ImageCollection(ASSET).filterBounds(box)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH", "angle"]))
    first, end = window or ((target - timedelta(days=4)).isoformat(), (target + timedelta(days=5)).isoformat())
    flood = pool.filterBounds(center).filterDate(first, end)
    properties = ["system:time_start", "relativeOrbitNumber_start", "orbitProperties_pass", "system:index"]
    count = flood.size().getInfo()
    if not count:
        print(f"{event}: absent central Sentinel-1 flood acquisition", flush=True)
        return
    scenes = flood.toList(count).map(lambda i: ee.Image(i).toDictionary(properties)).getInfo()
    ordered = sorted(scenes, key=lambda v: (
        abs((date.fromisoformat(iso_timestamp(v["system:time_start"])) - target).days), v["system:time_start"]))
    for scene in ordered if window else ordered[:1]:
        date_used = date.fromisoformat(iso_timestamp(scene["system:time_start"]))
        orbit = pool.filter(ee.Filter.eq("relativeOrbitNumber_start", scene["relativeOrbitNumber_start"])).filter(
            ee.Filter.eq("orbitProperties_pass", scene["orbitProperties_pass"]))
        post_collection = orbit.filterDate(date_used.isoformat(), (date_used + timedelta(days=1)).isoformat())
        pre_first = date_used - timedelta(days=100)
        pre_end = date_used - timedelta(days=15)
        pre_collection = orbit.filterDate(pre_first.isoformat(), pre_end.isoformat())
        pre_dates = sorted(set(map(iso_timestamp, pre_collection.aggregate_array("system:time_start").getInfo())))
        if len(pre_dates) >= 3:
            break
    if len(pre_dates) < 3:
        print(f"{event}: too few pre-event observations {pre_dates}", flush=True)
        return
    native = ee.Image(post_collection.first()).select("VV").projection()
    before = pre_collection.select(["VV", "VH"]).median().setDefaultProjection(native)
    during = post_collection.mosaic().setDefaultProjection(native)
    vv_before, vv_after, vh_before, vh_after = (before.select("VV"), during.select("VV"),
                                               before.select("VH"), during.select("VH"))
    delta_vv = vv_after.subtract(vv_before)
    delta_vh = vh_after.subtract(vh_before)
    permanent = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(80)
    valid = (pre_collection.select("VV").count().gte(3).And(vv_after.mask()).And(vh_after.mask())
             .And(during.select("angle").gte(30)).And(during.select("angle").lte(46)).And(permanent.Not()))
    wet = (valid.And(vv_before.gte(-15)).And(vv_after.lte(-16)).And(vh_after.lte(-21))
           .And(delta_vv.lte(-3)).And(delta_vh.lte(-1.5)))
    dry = valid.And(vv_after.gte(-14)).And(vv_before.gte(-15)).And(delta_vv.gte(-1))
    working = native.atScale(30)
    native_evidence = ee.Image.cat([valid, wet, dry]).rename(
        ["valid_fraction", "new_water_fraction", "dry_fraction"]).toFloat().unmask(0, False).setDefaultProjection(working)
    evidence = native_evidence.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
    step = NATIVE_STEP * (nominal_scale_m / 100)
    transform, grid = grid_for(bounds, [step, 0, -180, 0, -step, 90])
    columns = [boundary_band, "subbasin", "main_basin", "valid_fraction", "new_water_fraction", "dry_fraction"]
    data = read_grid(boundaries.addBands(evidence).select(columns).toDouble().unmask(-9999, False), grid, columns)
    assert list(data.dtype.names) == columns
    np.savez_compressed(out, **{key: data[key] for key in columns})
    meta = dict(event=event, region=name, dataset=ASSET, reported_event_day=reported,
                radar_day=date_used.isoformat(), pre_acquisitions=pre_dates, relative_orbit=scene["relativeOrbitNumber_start"],
                orbit_direction=scene["orbitProperties_pass"], anchor_lon_lat=xy, bbox_wsen=bounds,
                post_images=post_collection.aggregate_array("system:index").getInfo(),
                transform=transform, shape=list(data.shape), nominal_scale_m=nominal_scale_m,
                method="Same-track pre-event median versus flooded-date Sentinel-1 VV and VH. "
                       "Flood requires VV drop >=3 dB, VH drop >=1.5 dB, and dark post-event backscatter. "
                       "Dry controls retain bright VV and no large decrease. Stable JRC water excluded. "
                       f"Evidence summarized from a 30 m working grid to {nominal_scale_m} m label cells.")
    if window:
        meta["radar_window_start_inclusive_stop_exclusive"] = window
    receipt.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{event}: radar on {date_used}, {len(pre_dates)} baseline dates, {data.shape}.", flush=True)


if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    geometry = basin_background()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(labels, key, spec, geometry) for key, spec in SAR_EVENTS.items()]
        for job in jobs:
            job.result()
