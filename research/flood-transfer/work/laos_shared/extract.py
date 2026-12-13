"""Sample a common set of flood-susceptibility predictors at published points."""
from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DEFAULT_INDIA = WORK / "repo/data/processed/flood_dataset.csv"
DEFAULT_LAOS = WORK / "eight_studies/laos_analysis_rows.csv"
COLUMNS = [
    "elevation", "slope", "aspect", "curvature", "twi", "spi",
    "distance_to_river", "ndvi", "land_cover", "rainfall", "soil_texture",
]


def predictors():
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    grid = dem.projection()
    terrain = ee.Terrain.products(dem)
    slope = terrain.select("slope")
    aspect = terrain.select("aspect")
    curvature = dem.convolve(ee.Kernel.laplacian8(1, False)).rename("curvature")
    merit = ee.Image("MERIT/Hydro/v1_0_1").select("upa")
    stream = merit.gte(10).unmask(0)
    distance = (
        stream.distance(ee.Kernel.euclidean(5000, "meters"))
        .reproject(merit.projection())
        .unmask(5000)
        .rename("distance_to_river")
    )
    area = merit.max(0.01).multiply(1_000_000).divide(90)
    grad = slope.multiply(np.pi / 180).tan().max(0.001)
    twi = area.divide(grad).log().rename("twi")
    spi = area.multiply(grad).add(1).log().rename("spi")

    rainfall = (
        ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
        .filterDate("2008-01-01", "2018-01-01")
        .select("total_precipitation_sum")
        .map(lambda image: image.max(0))
        .sum().multiply(100).rename("rainfall")
    )
    greenness = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate("2013-01-01", "2018-01-01")
        .map(lambda image: image.select("NDVI").updateMask(image.select("SummaryQA").lte(1)))
        .median().multiply(0.0001).rename("ndvi")
    )
    land_cover = (
        ee.ImageCollection("MODIS/061/MCD12Q1")
        .filterDate("2017-01-01", "2018-01-01")
        .first().select("LC_Type1").rename("land_cover")
    )
    soil = ee.Image("OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02").select("b0").rename("soil_texture")
    stack = dem.addBands([slope, aspect, curvature, twi, spi, distance, greenness, land_cover, rainfall, soil])
    return stack.select(COLUMNS), grid


def load_points(india_file, laos_file):
    india = pd.read_csv(india_file, usecols=["lon", "lat", "event"])
    india.index.name = "rid"
    laos = pd.read_csv(laos_file, usecols=["East", "North"])
    lon, lat = Transformer.from_crs(32648, 4326, always_xy=True).transform(
        laos["East"].to_numpy(), laos["North"].to_numpy()
    )
    laos = pd.DataFrame({"lon": lon, "lat": lat})
    laos.index.name = "rid"
    assert india[["lon", "lat"]].notna().all().all() and len(laos) == 388
    return india, laos


def sample(stack, grid, points):
    features = [
        ee.Feature(ee.Geometry.Point([lon, lat]), {"rid": int(rid)})
        for rid, lon, lat in points[["lon", "lat"]].itertuples()
    ]
    reduced = stack.reduceRegions(
        collection=ee.FeatureCollection(features), reducer=ee.Reducer.first(),
        crs=grid, tileScale=4,
    ).map(lambda f: ee.Feature(None, f.toDictionary(["rid", *COLUMNS])))
    response = ee.data.computeFeatures(
        {"expression": reduced, "pageSize": len(points), "fileFormat": "PANDAS_DATAFRAME"}
    )
    response["rid"] = response["rid"].astype(int)
    response = response.set_index("rid").reindex(columns=COLUMNS)
    if response.index.has_duplicates or set(response.index) != set(points.index):
        raise ValueError("Returned row IDs do not match the requested points")
    return response


def save_chunk(stack, grid, points, result):
    if result.exists():
        cached = pd.read_csv(result, index_col="rid")
        if cached.index.is_unique and set(cached.index) == set(points.index) and list(cached.columns) == COLUMNS:
            return
        raise ValueError(f"Invalid cache: {result.name}")
    for attempt in range(3):
        try:
            data = sample(stack, grid, points)
            break
        except Exception as exc:
            details = str(exc).splitlines()[0][:600]
            print(f"{result.name} failed (try {attempt + 1}): {details}", flush=True)
            if attempt == 2:
                raise
            time.sleep(3 * 2**attempt + random.random())
    partial = result.with_suffix(".partial")
    data.to_csv(partial)
    partial.replace(result)
    print(f"{result.name}: {len(data)} rows and {int(data.isna().sum().sum())} missing values", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    parser.add_argument("--india", type=Path, default=DEFAULT_INDIA)
    parser.add_argument("--laos", type=Path, default=DEFAULT_LAOS)
    parser.add_argument("--out", type=Path, default=HERE / "sampled")
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ee.Initialize(project=args.project)
    ee.data.setDeadline(180_000)
    stack, grid = predictors()
    india, laos = load_points(args.india, args.laos)
    if args.pilot:
        frame = india.groupby("event").sample(16, random_state=1)
        save_chunk(stack, grid, frame, args.out / "pilot_india.csv")
        save_chunk(stack, grid, laos.iloc[:32], args.out / "pilot_laos.csv")
        return

    # Group nearby reads and keep the original row IDs.
    jobs = []
    for label, frame in [("laos", laos), ("india", india.sort_values(["event", "lon", "lat"]))]:
        items = []
        for start in range(0, len(frame), args.chunk_size):
            path = args.out / f"{label}_{start:05}.csv"
            items.append((frame.iloc[start:start + args.chunk_size], path))
        jobs.extend(items)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        tasks = [workers.submit(save_chunk, stack, grid, frame, path) for frame, path in jobs]
        for task in tasks:
            task.result()
    for label in ("laos", "india"):
        pieces = [pd.read_csv(path, index_col="rid") for _, path in jobs if path.name.startswith(label)]
        full = pd.concat(pieces).sort_index()
        expected = len(laos) if label == "laos" else len(india)
        assert np.array_equal(full.index, np.arange(expected))
        assert full.notna().any(axis=0).all()
        full.to_csv(args.out / f"{label}.csv")
        print(f"{label}: {len(full)} rows, missing by feature {full.isna().sum().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
