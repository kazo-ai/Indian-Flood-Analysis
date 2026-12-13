"""Extract E's established predictors at the new urban training locations."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import ee
import numpy as np
import pandas as pd

from urban_sources import EVENTS, HERE, PROJECT

WORK = HERE.parent
sys.path.insert(0, str(WORK / "india_def_150k"))
from features import WATER, DENSITY, SOIL, ABC, digest
from run_def import FEATURES
from benchmark_locked import load_features
from sample_rivers import COLUMNS, build_layers, coordinate_digest, sample_place
from stream_order import nearest, river_subset
from drainage import build_layer as drainage_layer
from permanent_water import ASSET as WATER_ASSET, MASK, distance
from soil import ASSET as SOIL_ASSET
from curve_number import ASSET as CN_ASSET
from extract_common import native_indices, save_csv

SAMPLES = HERE / "samples"
CACHED = HERE / "existing"


def urban_points():
    return {key: pd.read_csv(path, index_col="rid") for key in EVENTS
            if (path := SAMPLES / f"{key}_labels.csv").is_file()}


def drainage():
    layer, grid, _ = drainage_layer()
    count = json.loads((WORK / "india_def_150k/density_scaled/india.json").read_text())["normalized_kernel_cell_count"]
    return layer.multiply(count).rename(DENSITY), grid, [DENSITY]


def soil():
    raw = ee.Image(SOIL_ASSET).select("b1")
    return raw.updateMask(raw.gt(0)).multiply(.0001).rename(SOIL).toFloat(), raw.projection(), [SOIL]


def curve():
    raw = ee.Image(CN_ASSET).select([0], ["curve_number"])
    return raw.updateMask(raw.gt(0).And(raw.lte(100))).toFloat(), raw.projection(), ["curve_number"]


def river():
    image, grid = build_layers()
    return image, grid, COLUMNS


def water_layer():
    history = ee.ImageCollection(WATER_ASSET).filterDate("1984-01-01", "2000-01-01").select("waterClass")
    native = history.first().projection()
    dx, _, x0, _, dy, y0 = native.getInfo()["transform"]
    transform = [3 * dx, 0, x0, 0, 3 * dy, y0]
    grid = ee.Projection("EPSG:4326", transform)
    persistent = history.map(lambda img: img.eq(3).unmask(0, False)).sum().setDefaultProjection(native).gte(2)
    image = (persistent.reduceResolution(ee.Reducer.max(), maxPixels=32).reproject(grid)
             .unmask(0, False).rename(MASK).toByte())
    return image, transform


def main(*, rosters=None, samples=SAMPLES, cached=CACHED):
    ee.Initialize(project=PROJECT)
    ee.data.setDeadline(180_000)
    rosters = urban_points() if rosters is None else rosters
    assert rosters
    cached.mkdir(exist_ok=True)
    archive = ABC / "source/rivers_as.zip"
    with TemporaryDirectory(dir=HERE) as folder, ZipFile(archive) as z:
        for member in z.namelist():
            if Path(member).suffix.lower() in {".dbf", ".shx", ".prj", ".shp", ".sbn", ".sbx"}:
                z.extract(member, folder)
        shapefile, = Path(folder).rglob("*.shp")
        stream = {key: nearest(roster[["lon", "lat"]], river_subset(roster[["lon", "lat"]], shapefile))[["stream_order"]]
                  for key, roster in rosters.items()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        future_layers = {name: pool.submit(fn) for name, fn in
                         {"drainage": drainage, "soil": soil, "curve": curve, "river": river}.items()}
        layers = {name: job.result() for name, job in future_layers.items()}
    surface, transform = water_layer()
    for name, roster in rosters.items():
        points = roster[["lon", "lat"]]
        base = load_features(name, samples)
        row, col = native_indices(points, transform)
        historical = distance(points.assign(row=row, col=col), surface, transform, cached / f"{name}_water.csv")
        x = base.join(stream[name]).join(historical)
        for key, (layer, grid, columns) in layers.items():
            directory = cached / key
            directory.mkdir(exist_ok=True)
            sample_place(name, layer, grid, grid.getInfo(), columns=columns, directory=directory,
                         tile_size=512, locations=points, layer_metadata={"same_definition_as": "E"})
            x = x.join(pd.read_csv(directory / f"{name}.csv", index_col="rid", float_precision="round_trip"))
        table = x[FEATURES["E"]].astype(float)
        assert table.index.equals(roster.index)
        out = cached / f"{name}.csv"
        save_csv(table, out)
        out.with_suffix(".json").write_text(json.dumps(
            dict(rows=len(table), coordinate_sha256=coordinate_digest(points), feature_sha256=digest(out),
                 label_sha256=digest(samples / f"{name}_labels.csv"), missing=table.isna().sum().to_dict()),
            indent=2) + "\n")
        print(name, "all E features", len(table), table.isna().sum().to_dict(), flush=True)


if __name__ == "__main__":
    main()
