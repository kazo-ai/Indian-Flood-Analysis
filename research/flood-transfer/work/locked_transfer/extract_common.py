"""Sample common predictors for a precommitted India-only selection benchmark."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import ee
import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
import sys
sys.path.insert(0, str(WORK / "laos_shared"))
from extract import COLUMNS, DEFAULT_INDIA, DEFAULT_LAOS, load_points, predictors

ADDED = ["hand", "relative_elevation_300m", "relief_300m", "channel_fraction_1km"]
ALL = COLUMNS + ADDED
SENTINEL = -99999
YEOJU = Path.home() / "Downloads/Yeoju_reproducibility.zip"
YANGON = WORK.parent / "outputs/yangon/yangon_table_s1.csv"


def extra_predictors():
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    hydro = ee.Image("MERIT/Hydro/v1_0_1")
    hand = hydro.select("hnd").rename("hand")
    local_mean = dem.focalMean(radius=300, kernelType="circle", units="meters")
    relief = (
        dem.focalMax(radius=300, kernelType="circle", units="meters")
        .subtract(dem.focalMin(radius=300, kernelType="circle", units="meters"))
        .rename("relief_300m")
    )
    relative = dem.subtract(local_mean).rename("relative_elevation_300m")
    stream = hydro.select("upa").gte(10).toFloat().unmask(0)
    density = (
        stream.focalMean(radius=1000, kernelType="circle", units="meters")
        .reproject(hydro.select("upa").projection())
        .rename("channel_fraction_1km")
    )
    return hand.addBands([relative, relief, density]).select(ADDED)


def yeoju_points(path, verify_labels=False):
    with ZipFile(path) as z:
        metadata = json.loads(z.read("raster_metadata.json"))[0]
        total = 308_154
        cell = np.full(total, -1, dtype=np.int64)
        labels = np.full(total, -1, dtype=np.int8)
        folds = np.full(total, -1, dtype=np.int8)
        for f in range(5):
            name = f"gnn_sensitivity/GraphSAGE_K8_Euclidean_integer_f{f}.npz"
            with np.load(io.BytesIO(z.read(name))) as part:
                i = part["index"]
                assert (cell[i] == -1).all()
                cell[i] = part["cell_id"]
                if verify_labels:
                    labels[i] = part["y"]
                    folds[i] = f
        assert (cell >= 0).all() and len(set(cell)) == total
        if verify_labels:
            with np.load(io.BytesIO(z.read("grid_labels.npz"))) as grid:
                ids = grid["cell_id"]
                j = np.searchsorted(ids, cell)
                assert np.array_equal(cell, ids[j])
                assert np.array_equal(labels, grid["y"][j])
    row, col = np.divmod(cell, metadata["width"])
    a, b, c, d, e, f, _, _, _ = metadata["transform"]
    x, y = (col + .5) * a + (row + .5) * b + c, (col + .5) * d + (row + .5) * e + f
    lon, lat = Transformer.from_crs(metadata["crs"], "EPSG:4326", always_xy=True).transform(x, y)
    out = pd.DataFrame({"lon": lon, "lat": lat, "cell_id": cell})
    if verify_labels:
        out = out.assign(flood=labels, outer_fold=folds)
    return out


def points_for(place, yeoju_file, yangon_file):
    if place == "yeoju":
        return yeoju_points(yeoju_file)
    if place == "yangon":
        a = pd.read_csv(yangon_file, usecols=["longitude_deg", "latitude_deg"])
        return a.rename(columns={"longitude_deg": "lon", "latitude_deg": "lat"})
    india, laos = load_points(DEFAULT_INDIA, DEFAULT_LAOS)
    return india if place == "india" else laos


def point_values(image, grid, columns, points):
    features = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"rid": int(i)})
        for i, lon, lat in points[["lon", "lat"]].itertuples()
    ])
    reducer = ee.Reducer.first()
    if len(columns) == 1:
        reducer = reducer.setOutputs(columns)
    output = image.reduceRegions(features, reducer, crs=grid, tileScale=4)
    table = output.map(lambda f: ee.Feature(None, f.toDictionary(["rid", *columns])))
    data = ee.data.computeFeatures(
        {"expression": table, "pageSize": len(points), "fileFormat": "PANDAS_DATAFRAME"}
    )
    values = data.set_index(data.pop("rid").astype(int)).reindex(columns=columns)
    values.index.name = "rid"
    return values


def fetch_chunk(image, grid, columns, points, path):
    if path.exists():
        data = pd.read_csv(path, index_col="rid")
    else:
        data = point_values(image, grid, columns, points)
        save_csv(data, path)
        print(path.name, len(data), int(data.isna().sum().sum()), flush=True)
    assert data.index.is_unique and set(data.index) == set(points.index)
    assert list(data.columns) == columns
    return data


def save_csv(df, path):
    temp = path.with_suffix(".tmp")
    df.to_csv(temp)
    temp.replace(path)


def sample_sparse(image, grid, columns, points, name, out, workers):
    if name == "india":
        points = points.sort_values(["event", "lon", "lat"])
    jobs = [
        (points.iloc[start:start + 1600], out / f"{name}_{start:05}.csv")
        for start in range(0, len(points), 1600)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_chunk, image, grid, columns, group, path) for group, path in jobs]
        result = pd.concat([f.result() for f in futures]).sort_index()
    assert np.array_equal(result.index, np.arange(len(points)))
    save_csv(result, out / f"{name}.csv")


def native_indices(points, transform):
    sx, kx, x0, ky, sy, y0 = transform
    assert kx == ky == 0 and sx > 0 and sy < 0
    r = np.floor((points.lat.to_numpy() - y0) / sy).astype(int)
    c = np.floor((points.lon.to_numpy() - x0) / sx).astype(int)
    return r, c


def dense_tile(image, crs, transform, columns, cells, path):
    if path.exists():
        return pd.read_csv(path, index_col="rid")
    rr, cc = cells["row"].to_numpy(), cells["col"].to_numpy()
    row0, col0 = int(rr.min()), int(cc.min())
    sx, _, x0, _, sy, y0 = transform
    arg = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "bandIds": columns,
        "grid": {
            "dimensions": {"width": int(cc.max()) - col0 + 1, "height": int(rr.max()) - row0 + 1},
            "affineTransform": {"scaleX": sx, "scaleY": sy, "shearX": 0, "shearY": 0,
                                "translateX": x0 + col0*sx, "translateY": y0 + row0*sy},
            "crsCode": crs,
        },
    }
    raw = ee.data.computePixels(arg)[rr - row0, cc - col0]
    values = pd.DataFrame({name: raw[name] for name in columns}, index=cells.index)
    values = values.replace(SENTINEL, np.nan)
    values.index.name = "rid"
    save_csv(values, path)
    print(path.name, len(values), int(values.isna().sum().sum()), flush=True)
    return values


def sample_dense(image, grid, columns, points, out, workers):
    info = grid.getInfo()
    transform = info["transform"]
    crs = info["crs"]
    pixels = image.toDouble().unmask(SENTINEL, False)
    row, col = native_indices(points, transform)
    cells = pd.DataFrame({"row": row, "col": col, "tile_r": row // 256, "tile_c": col // 256})
    jobs = [(block, out/f"yeoju_tile_{r}_{c}.csv") for (r, c), block in cells.groupby(["tile_r", "tile_c"])]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(dense_tile, pixels, crs, transform, columns, block, path) for block, path in jobs]
        result = pd.concat([task.result() for task in tasks]).sort_index()
    assert np.array_equal(result.index, np.arange(len(points)))
    # Use point sampling on ERA5-Land pixel edges.
    climate = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").first().projection().getInfo()
    sx, _, x0, _, sy, y0 = transform
    rain_x, _, rain_x0, _, rain_y, rain_y0 = climate["transform"]
    lon_edge = ((x0 + (col + 0.5) * sx) - rain_x0) / rain_x
    lat_edge = ((y0 + (row + 0.5) * sy) - rain_y0) / rain_y
    boundary = (np.abs(lon_edge - np.rint(lon_edge)) < 1e-6) | (np.abs(lat_edge - np.rint(lat_edge)) < 1e-6)
    edges = points.loc[boundary]
    print(f"Checking {len(edges)} Yeoju points on the rainfall grid edges", flush=True)
    if len(edges):
        ranges = [edges.iloc[i:i + 1000] for i in range(0, len(edges), 1000)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(fetch_chunk, image.select("rainfall"), grid, ["rainfall"],
                            part, out / f"yeoju_rain_edge_points_{i:03}.csv")
                for i, part in enumerate(ranges)
            ]
            edge_values = pd.concat([task.result() for task in tasks])["rainfall"]
        assert edge_values.notna().any(), "No valid rainfall values were returned for the edges"
        result.loc[edge_values.index, "rainfall"] = edge_values
    spot = points.sample(64, random_state=41)
    expected = point_values(image, grid, columns, spot).sort_index()
    observed = result.loc[expected.index]
    close = np.isclose(expected, observed, atol=1e-5, equal_nan=True)
    mismatch = [(int(expected.index[i]), columns[j], expected.iat[i, j], observed.iat[i, j])
                for i, j in zip(*np.where(~close))]
    assert not mismatch, mismatch[:20]
    print("Yeoju point/raster agreement:", len(spot), "checked rows", flush=True)
    save_csv(result, out / "yeoju.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("places", nargs="+", choices=["india", "laos", "yangon", "yeoju"])
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    parser.add_argument("--out", type=Path, default=HERE/"sampled")
    parser.add_argument("--yeoju", type=Path, default=YEOJU)
    parser.add_argument("--yangon", type=Path, default=YANGON)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ee.Initialize(project=args.project)
    ee.data.setDeadline(185_000)
    base, grid = predictors()
    extra = extra_predictors()
    for name in args.places:
        points = points_for(name, args.yeoju, args.yangon)
        image, columns = (extra, ADDED) if name in ("india", "laos") else (base.addBands(extra), ALL)
        if args.pilot:
            points = points.sample(min(64, len(points)), random_state=10).reset_index(drop=True)
        if name == "yeoju" and not args.pilot:
            sample_dense(image, grid, columns, points, args.out, args.workers)
        else:
            sample_sparse(image, grid, columns, points, name, args.out, args.workers)


if __name__ == "__main__":
    main()
