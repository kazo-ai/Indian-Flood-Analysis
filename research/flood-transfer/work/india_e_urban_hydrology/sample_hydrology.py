"""Sample buffered FABDEM depression depth and local routed impervious area."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
import subprocess
import sys
import time

import ee
import numpy as np
import pandas as pd

from urban_sources import HERE, PROJECT

WORK = HERE.parent
sys.path.insert(0, str(WORK / "india_def_150k"))
from features import digest, locations
from no_annual_rain import SITES
from sample_rivers import coordinate_digest, save_csv
from extract_common import native_indices
from urban_existing import urban_points

DEPRESSION = "depression_depth_m"
UPSTREAM = "upstream_impervious_m2"
FABDEM = "projects/sat-io/open-datasets/FABDEM"
MERIT = "MERIT/Hydro/v1_0_1"
GAIA = "Tsinghua/FROM-GLC/GAIA/v10"
RADIUS = 1000.0
MISSING = -99999.0
DEGREES_M = 111195.08
OUT = HERE / "hydrology"


def kernels():
    path = HERE / "terrain_kernels.dylib"
    source = HERE / "terrain_kernels.cpp"
    if not path.exists() or path.stat().st_mtime < source.stat().st_mtime:
        draft = path.with_suffix(".tmp")
        subprocess.run(["clang++", "-O3", "-std=c++17", "-dynamiclib", str(source), "-o", str(draft)], check=True)
        draft.replace(path)
    library = ctypes.CDLL(str(path))
    float32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    float64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    int32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    i, f = ctypes.c_int, ctypes.c_float
    library.depression_depth.argtypes = [float32, i, i, f, float32]
    library.depression_depth.restype = None
    library.upstream_impervious.argtypes = [int32, float32, float64, ctypes.c_double, ctypes.c_double,
                                           i, i, int32, i, float32]
    library.upstream_impervious.restype = None
    hills = np.full((5, 5), 10, dtype=np.float32)
    hills[2, 2] = 7
    depth = np.empty_like(hills)
    library.depression_depth(hills, 5, 5, MISSING, depth)
    assert depth[2, 2] == 3 and depth.sum() == 3
    flow = np.array([[1, 1, 0]], dtype=np.int32)
    cover = np.array([[0.25, 0.5, 0]], dtype=np.float32)
    amount = np.zeros(1, dtype=np.float32)
    library.upstream_impervious(flow, cover, np.ones(1), 1., 2., 1, 3,
                               np.array([2], dtype=np.int32), 1, amount)
    assert amount[0] == .75
    return library


def sources(kind):
    if kind == "depression":
        step = 1.0 / 3600
        transform = [step, 0, -180 - step / 2, 0, -step, 90 + step / 2]
        image = ee.ImageCollection(FABDEM).mosaic().select([0], ["elevation"]).toFloat().unmask(MISSING, False)
        return image, transform, ["elevation"], DEPRESSION, 1536
    direction = ee.Image(MERIT).select("dir")
    grid = direction.projection()
    paved = ee.Image(GAIA).select("change_year_index").gte(2).unmask(0, False).toFloat()
    fraction = paved.reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(grid).rename("impervious")
    image = direction.unmask(-1, False).addBands(fraction).toFloat()
    return image, grid.getInfo()["transform"], ["dir", "impervious"], UPSTREAM, 640


def read(image, grid, bands):
    for attempt in range(4):
        try:
            return ee.data.computePixels({"expression": image, "grid": grid, "bandIds": bands,
                                          "fileFormat": "NUMPY_NDARRAY"})
        except (ee.EEException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def tile(part, image, transform, bands, name, library, output):
    if output.exists():
        data = pd.read_csv(output, index_col="rid", float_precision="round_trip")
        assert data.index.equals(part.index) and list(data) == [name]
        return data
    dx, _, x0, _, dy, y0 = transform
    if name == DEPRESSION:
        pad_r = pad_c = 64
    else:
        equator_width = dx * DEGREES_M
        pad_r = math.ceil(RADIUS / (abs(dy) * DEGREES_M)) + 2
        pad_c = math.ceil(RADIUS / (equator_width * math.cos(math.radians(part.lat.abs().max() + 1)))) + 2
    row0, col0 = int(part.row.min()) - pad_r, int(part.col.min()) - pad_c
    rows, cols = int(part.row.max()) - row0 + pad_r + 1, int(part.col.max()) - col0 + pad_c + 1
    grid = dict(dimensions=dict(width=cols, height=rows), crsCode="EPSG:4326",
                affineTransform=dict(scaleX=dx, scaleY=dy, shearX=0, shearY=0,
                                     translateX=x0 + col0 * dx, translateY=y0 + row0 * dy))
    values = read(image, grid, bands)
    assert values.shape == (rows, cols)
    rr = part.row.to_numpy() - row0
    cc = part.col.to_numpy() - col0
    if name == DEPRESSION:
        raster = np.ascontiguousarray(values["elevation"], dtype=np.float32)
        depth = np.empty(raster.shape, dtype=np.float32)
        library.depression_depth(raster, rows, cols, MISSING, depth)
        sampled = depth[rr, cc]
    else:
        directions = np.ascontiguousarray(values["dir"], dtype=np.int32)
        fraction = np.ascontiguousarray(values["impervious"], dtype=np.float32)
        assert fraction.min() >= 0 and fraction.max() <= 1.000001
        latitude = y0 + (row0 + np.arange(rows) + .5) * dy
        widths = dx * DEGREES_M * np.cos(np.deg2rad(latitude))
        indices, inverse = np.unique(rr * cols + cc, return_inverse=True)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        amount = np.zeros(len(indices), dtype=np.float32)
        library.upstream_impervious(directions, fraction, widths, abs(dy) * DEGREES_M,
                                    RADIUS, rows, cols, indices, len(indices), amount)
        sampled = amount[inverse]
    data = pd.DataFrame({name: sampled}, index=part.index.rename("rid"))
    assert data[name].dropna().ge(0).all()
    save_csv(data, output)
    return data


def sample(site, points, image, transform, bands, name, size, library):
    root = OUT / name
    root.mkdir(exist_ok=True, parents=True)
    identity = coordinate_digest(points)
    out, receipt = root / f"{site}.csv", root / f"{site}.json"
    if out.exists() and receipt.exists():
        saved = json.loads(receipt.read_text())
        assert saved["coordinate_sha256"] == identity and saved["feature_sha256"] == digest(out)
        print(site, name, "reused", flush=True)
        return
    cache = root / f"{site}_{identity[:12]}"
    cache.mkdir(exist_ok=True)
    row, col = native_indices(points, transform)
    batches = list(points.assign(row=row, col=col).groupby([row // size, col // size]))
    print(site, name, len(points), "locations in", len(batches), "tiles", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks = [pool.submit(tile, chunk, image, transform, bands, name, library, cache / f"{r}_{c}.csv")
                 for (r, c), chunk in batches]
        parts = []
        for i, task in enumerate(tasks, start=1):
            parts.append(task.result())
            if i % 50 == 0:
                print(site, name, i, "/", len(batches), "tiles", flush=True)
    data = pd.concat(parts).sort_index()
    assert data.index.equals(points.index) and data[name].notna().any()
    save_csv(data, out)
    metadata = {"assets": [FABDEM] if name == DEPRESSION else [MERIT, GAIA], "grid": transform,
                "definition": "D8 Priority-Flood fill increment over a FABDEM tile with a 64-cell halo."
                if name == DEPRESSION else "2017 GAIA impervious surface routed upstream along MERIT D8 "
                "flow paths of up to 1 km to the sampled 90 m cell, including that cell.",
                "rows": len(data), "columns": [name], "missing": int(data[name].isna().sum()),
                "coordinate_sha256": identity, "feature_sha256": digest(out)}
    receipt.write_text(json.dumps(metadata, indent=2) + "\n")
    print(site, name, "finished", metadata["missing"], "missing", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["depression", "upstream"])
    parser.add_argument("group", choices=["original", "urban", "external"])
    args = parser.parse_args()
    ee.Initialize(project=PROJECT)
    ee.data.setDeadline(180_000)
    library = kernels()
    layer = sources(args.kind)
    if args.group == "urban":
        rosters = {name: points[["lon", "lat"]] for name, points in urban_points().items()}
    else:
        rosters = {site: locations(site) for site in (("india",) if args.group == "original" else SITES)}
    for site, points in rosters.items():
        sample(site, points, *layer, library)
