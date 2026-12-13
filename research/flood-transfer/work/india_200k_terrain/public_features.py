"""Download predictors on whole, documented public event raster windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
import os
from pathlib import Path
import sys
import time

import ee
import numpy as np

from public_gfd import bounded_terrain
from public_raster import event_grids

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
NODATA = -99999
sys.path.insert(0, str(WORK / "india_def_150k"))
from features import DENSITY, SOIL
from drainage import build_layer as build_density
from extract_common import ALL, extra_predictors, predictors
from sample_rivers import build_layers

COLUMN_ORDER = [*ALL, "low_hand_fraction_1km", "max_log_upstream_area_1km", "curve_number", DENSITY, SOIL,
                "same_month_water", "history_coverage"]


def source_layers():
    base, native = predictors()
    terrain, _ = bounded_terrain()
    monthly = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate("2008-01-01", "2018-01-01")
    rain_src = monthly.select("total_precipitation_sum")
    climate = rain_src.map(lambda im: im.max(0)).sum().reproject(ee.Image(rain_src.first()).projection())
    climate = climate.multiply(100).rename("rainfall")
    base = base.addBands(terrain.select("ndvi"), overwrite=True).addBands(climate, overwrite=True)
    base = base.addBands(extra_predictors()).select(ALL).reproject(native)
    rivers, _ = build_layers()
    curve_raw = ee.Image("users/jaafarhadi/GCN250/GCN250Average").select([0], ["curve_number"])
    curve = curve_raw.updateMask(curve_raw.gt(0).And(curve_raw.lte(100)))
    soil_raw = ee.Image("projects/sat-io/open-datasets/HiHydroSoilv2_0/ksat/Ksat_0-5cm_M_250m").select("b1")
    soil = soil_raw.updateMask(soil_raw.gt(0)).multiply(.0001).rename(SOIL)
    density, _, _ = build_density()
    return base.addBands([rivers, curve, density, soil])


def dated_water(meta, projection):
    if "radar_day" in meta:
        event = date.fromisoformat(meta["radar_day"])
    else:
        event = datetime.fromtimestamp(meta["system:time_start"] / 1000, tz=timezone.utc).date()
    history = ee.ImageCollection("JRC/GSW1_4/MonthlyHistory").filterDate("1984-01-01", f"{min(event.year, 2022)}-01-01")
    history = history.filter(ee.Filter.eq("month", event.month)).select("water")
    native = ee.Image(history.first()).projection()
    mask = history.map(lambda im: im.eq(2).rename("wet").addBands(im.gt(0).rename("seen")))
    tally = mask.sum().reproject(native)
    wet, seen = tally.select("wet"), tally.select("seen")
    enough = seen.gte(5)
    recurring = enough.And(wet.divide(seen.max(1)).gte(.20))
    flags = ee.Image.cat([recurring, enough]).rename(["same_month_water", "history_coverage"])
    return (flags.toFloat().unmask(0, False).setDefaultProjection(native)
            .reduceResolution(ee.Reducer.mean(), maxPixels=512).reproject(projection))


def permanent_water():
    yearly = (ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filterDate("1984-01-01", "2000-01-01")
              .select("waterClass"))
    native = ee.Image(yearly.first()).projection()
    dx, _, x0, _, dy, y0 = native.getInfo()["transform"]
    transform = [3 * dx, 0, x0, 0, 3 * dy, y0]
    grid = ee.Projection("EPSG:4326", transform)
    persistent = yearly.map(lambda im: im.eq(3).unmask(0, False)).sum().setDefaultProjection(native).gte(2)
    return (persistent.reduceResolution(ee.Reducer.max(), maxPixels=32).reproject(grid)
            .unmask(0, False).rename("water_mask").toByte()), transform


def read_pixels(image, bands, r0, c0, height, width, transform):
    dx, _, x0, _, dy, y0 = transform
    grid = dict(dimensions={"width": width, "height": height}, crsCode="EPSG:4326",
                affineTransform=dict(scaleX=dx, scaleY=dy, shearX=0, shearY=0,
                                     translateX=x0 + c0 * dx, translateY=y0 + r0 * dy))
    for attempt in range(4):
        try:
            return ee.data.computePixels({"expression": image, "grid": grid, "bandIds": bands,
                                          "fileFormat": "NUMPY_NDARRAY"})
        except ee.EEException as exc:
            if attempt == 3 or "Too Many Requests" not in str(exc):
                raise
            time.sleep(3 * 2 ** attempt)


def write_water(event, meta, stable, stable_transform, out):
    path = out / f"{event}_water.npz"
    if path.exists():
        return
    west, south, east, north = meta["bbox_wsen"]
    dx, _, x0, _, dy, y0 = stable_transform
    halo = .080
    left, right = int(np.floor((west-halo-x0)/dx)), int(np.ceil((east+halo-x0)/dx))
    top, bottom = int(np.floor((north+halo-y0)/dy)), int(np.ceil((south-halo-y0)/dy))
    water = np.empty((bottom-top, right-left), dtype=np.uint8)
    for r0 in range(top, bottom, 512):
        for c0 in range(left, right, 512):
            height, width = min(512, bottom-r0), min(512, right-c0)
            tile = read_pixels(stable, ["water_mask"], r0, c0, height, width, stable_transform)
            water[r0-top:r0-top+height, c0-left:c0-left+width] = tile["water_mask"]
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, mask=water, transform=[dx, 0, x0+left*dx, 0, dy, y0+top*dy])
    tmp.replace(path)


def write_event(event, meta, common, stable, stable_transform, out):
    output = out / f"{event}.npz"
    if output.exists():
        write_water(event, meta, stable, stable_transform, out)
        return
    ny, nx = meta["shape"]
    projection = ee.Projection("EPSG:4326", meta["transform"])
    image = common.addBands(dated_water(meta, projection)).select(COLUMN_ORDER).toFloat().unmask(NODATA, False)
    output_values = {name: np.empty((ny, nx), dtype=np.float32) for name in COLUMN_ORDER}
    for r0 in range(0, ny, 320):
        for c0 in range(0, nx, 320):
            height, width = min(320, ny-r0), min(320, nx-c0)
            raw = read_pixels(image, COLUMN_ORDER, r0, c0, height, width, meta["transform"])
            for name in COLUMN_ORDER:
                output_values[name][r0:r0+height, c0:c0+width] = raw[name]
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **output_values)
    tmp.replace(output)
    write_water(event, meta, stable, stable_transform, out)
    print(event, (ny, nx), len(COLUMN_ORDER), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("events", nargs="+")
    args = cli.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(120_000)
    common = source_layers()
    stable, stable_transform = permanent_water()
    sources = {event: meta for event, _, meta in event_grids()}
    assert set(args.events).issubset(sources)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {pool.submit(write_event, event, sources[event], common, stable,
                             stable_transform, args.destination): event for event in args.events}
        for task in as_completed(tasks):
            try:
                task.result()
            except (ee.EEException, OSError) as exc:
                print(tasks[task], type(exc).__name__, str(exc).splitlines()[0][:320], flush=True)


if __name__ == "__main__":
    main()
