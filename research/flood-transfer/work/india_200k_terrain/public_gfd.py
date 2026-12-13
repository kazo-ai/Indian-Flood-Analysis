"""Search public GFD event rasters by published ID. Runs without any project point data."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import ee
import numpy as np
import pandas as pd

from design import PROFILES, TERRAIN

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
CATALOG = WORK / "india_events_150k/source/gfd_catalog.json"
OUT = HERE / "public_gfd_candidates"
GFD = "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"
PILOT = {1747, 2049, 2686, 2758, 3104, 3208, 3496, 3856, 3960, 4154, 4188, 4355, 4499}

def bounded_terrain():
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    relief = dem.focalMax(300, "circle", "meters").subtract(dem.focalMin(300, "circle", "meters"))
    hydro = ee.Image("MERIT/Hydro/v1_0_1")
    drainage = hydro.select("upa")
    stream_distance = (drainage.gte(10).unmask(0).distance(ee.Kernel.euclidean(5000, "meters"))
                       .reproject(drainage.projection()).unmask(5000))
    collection = ee.ImageCollection("MODIS/061/MOD13Q1").filterDate("2013-01-01", "2018-01-01")
    greenness = collection.map(lambda image: image.select("NDVI").updateMask(image.select("SummaryQA").lte(1)))
    ndvi_grid = ee.Image(collection.first()).select("NDVI").projection()
    ndvi = greenness.median().reproject(ndvi_grid).multiply(.0001)
    common = ee.Image.cat([dem, ee.Terrain.slope(dem), hydro.select("hnd"), stream_distance, relief, ndvi]).rename(TERRAIN)
    return common, dem.projection()


def match(image, bounds):
    feasible = image.select("elevation").mask()
    for col, (low, high) in bounds.items():
        series = image.select(col)
        feasible = feasible.And(series.gte(low)).And(series.lte(high))
    return feasible


def event_window(event):
    xcoords, ycoords = np.asarray(event["bounds"], dtype=float).T
    x, y = event["dfo_centroid_x"], event["dfo_centroid_y"]
    # Clip the search to the published flood extent.
    window = [max(xcoords.min(), x - 1.65), max(ycoords.min(), y - 1.65),
              min(xcoords.max(), x + 1.65), min(ycoords.max(), y + 1.65)]
    return ee.Geometry.Rectangle(window, proj="EPSG:4326", geodesic=False), window


def sample(event, collection, india, terrain):
    identifier = int(event["id"])
    output = OUT / f"gfd_{identifier}.csv.gz"
    receipt = output.with_suffix("").with_suffix(".json")
    if output.exists() and receipt.exists():
        return json.loads(receipt.read_text())
    region, bounds = event_window(event)
    image = ee.Image(collection.filter(ee.Filter.eq("id", identifier)).first())
    mapped = image.select("flooded")
    projection = mapped.projection()
    has_water = (image.select("jrc_perm_water").unmask(0, False).toFloat()
                 .reduceResolution(ee.Reducer.mean(), maxPixels=512).reproject(projection))
    clear = image.select("clear_views").gte(2).And(image.select("clear_perc").gte(.20))
    inside = ee.Image.constant(1).clip(india).reproject(projection)
    mask = clear.And(has_water.lte(.10)).And(inside)
    wet = mapped.eq(1).And(mask).unmask(0, False).reproject(projection)
    neighbor = wet.focalMax(4000, "circle", "meters").And(wet.focalMax(500, "circle", "meters").Not())
    dry = mapped.eq(0).And(mask).And(neighbor)
    valid = wet.Or(dry)
    profile = None
    for idx, limits in enumerate(PROFILES.values()):
        masked = mapped.add(idx * 2).updateMask(match(terrain, limits)).toByte()
        profile = masked if profile is None else profile.blend(masked)
    labels = profile.rename("stratum").updateMask(valid).reproject(projection)
    coords = ee.Image.pixelLonLat().rename(["lon", "lat"])
    fields = ["stratum", "lon", "lat", *TERRAIN]
    # Sample pixel centers from the public rasters.
    sample_points = labels.addBands(coords).addBands(terrain).stratifiedSample(
        numPoints=1200, classBand="stratum", projection=projection, region=region, seed=43,
        classValues=[0, 1, 2, 3], classPoints=[2400, 1200, 2400, 1200], tileScale=4,
    ).select(fields)
    data = ee.data.computeFeatures({"expression": sample_points, "fileFormat": "PANDAS_DATAFRAME", "pageSize": 1000})
    df = data.reindex(columns=fields)
    cap = df.groupby("stratum").size()
    when = datetime.fromtimestamp(event["system:time_start"] / 1000, tz=timezone.utc).date().isoformat()
    record = dict(event=f"gfd_{identifier}", event_start=when, public_bounds=bounds,
                  wet_laos=int(cap.get(1, 0)), dry_laos=int(cap.get(0, 0)),
                  wet_yeoju=int(cap.get(3, 0)), dry_yeoju=int(cap.get(2, 0)),
                  source=GFD, limitation="Capped public sample before local duplicate and matched-dry checks")
    draft = output.with_suffix(".tmp")
    df.to_csv(draft, index=False, compression="gzip")
    draft.replace(output)
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", choices=("pilot", "all"))
    args = cli.parse_args()
    events = json.loads(CATALOG.read_text())
    if args.scope == "pilot":
        events = [e for e in events if e["id"] in PILOT]
    OUT.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(120_000)
    collection = ee.ImageCollection(GFD)
    india = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "India")).geometry()
    terrain, _ = bounded_terrain()
    with ThreadPoolExecutor(max_workers=7) as pool:
        tasks = {pool.submit(sample, event, collection, india, terrain): event["id"] for event in events}
        for task in as_completed(tasks):
            try:
                row = task.result()
                print(row["event"], [row[k] for k in ("wet_laos", "dry_laos", "wet_yeoju", "dry_yeoju")], flush=True)
            except (ee.EEException, OSError) as exc:
                print(tasks[task], type(exc).__name__, str(exc).splitlines()[0][:260], flush=True)


if __name__ == "__main__":
    main()
