"""Distance to persistent water in a JRC Landsat baseline that ends in 1999."""
from concurrent.futures import ThreadPoolExecutor
import os
import time

import ee
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from features import HERE, ROSTERS, WATER, locations, save_layer
from extract_common import native_indices, point_values

ASSET = "JRC/GSW1_4/YearlyHistory"
YEARS = [1984, 1999]
EARTH_M = 6371008.8
LIMIT_M = 5000
BLOCK = 768
MASK = "permanent"


def unit_vectors(lon, lat):
    x, y = np.deg2rad(lon), np.deg2rad(lat)
    return np.column_stack((np.cos(x) * np.cos(y), np.sin(x) * np.cos(y), np.sin(y)))


def distance(points, image, transform, cache):
    if cache.exists():
        result = pd.read_csv(cache, index_col="rid")[WATER]
        assert result.index.equals(points.index)
        return result
    dx, _, x0, _, dy, y0 = transform
    y_factor = np.cos(np.deg2rad(points.lat.abs().max() + 1))
    pad_row = int(np.ceil(LIMIT_M / (abs(dy) * 111195.08))) + 3
    pad_col = int(np.ceil(LIMIT_M / (dx * 111195.08 * y_factor))) + 3
    row0, col0 = int(points.row.min()) - pad_row, int(points.col.min()) - pad_col
    width, height = int(points.col.max()) - col0 + pad_col + 1, int(points.row.max()) - row0 + pad_row + 1
    grid = dict(dimensions=dict(width=width, height=height), crsCode="EPSG:4326",
                affineTransform=dict(scaleX=dx, scaleY=dy, shearX=0, shearY=0,
                                     translateX=x0 + col0 * dx, translateY=y0 + row0 * dy))
    for attempt in range(4):
        try:
            raster = ee.data.computePixels({"expression": image, "fileFormat": "NUMPY_NDARRAY",
                                           "bandIds": [MASK], "grid": grid})[MASK]
            break
        except (ee.EEException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    assert raster.shape == (height, width) and raster.max() <= 1
    rr, cc = np.where(raster)
    values = np.full(len(points), LIMIT_M, dtype=float)
    if len(rr):
        waters = unit_vectors(x0 + (cc + col0 + 0.5) * dx, y0 + (rr + row0 + 0.5) * dy)
        land = unit_vectors(points.lon, points.lat)
        limit = 2 * np.sin(LIMIT_M / (2 * EARTH_M))
        chord, _ = cKDTree(waters).query(land, distance_upper_bound=limit)
        finite = np.isfinite(chord)
        values[finite] = 2 * EARTH_M * np.arcsin(chord[finite] / 2)
        for i in np.linspace(0, len(land) - 1, min(3, len(land)), dtype=int):
            expected = np.minimum(LIMIT_M, 2 * EARTH_M * np.arcsin(np.linalg.norm(waters - land[i], axis=1).min() / 2))
            assert abs(values[i] - expected) < 1e-7
    result = pd.Series(values, index=points.index.rename("rid"), name=WATER)
    tmp = cache.with_suffix(".tmp")
    result.to_csv(tmp)
    tmp.replace(cache)
    print(cache.parent.name, cache.stem, len(result), int(result.lt(LIMIT_M).sum()), flush=True)
    return result


def main():
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    collection = ee.ImageCollection(ASSET).filterDate("1984-01-01", "2000-01-01").select("waterClass")
    assert sorted(collection.aggregate_array("year").getInfo()) == list(range(YEARS[0], YEARS[1] + 1))
    native = collection.first().projection()
    info = native.getInfo()
    dx, _, x0, _, dy, y0 = info["transform"]
    transform = [3 * dx, 0, x0, 0, 3 * dy, y0]
    grid = ee.Projection(info["crs"], transform)
    persistent = collection.map(lambda img: img.eq(3).unmask(0, False)).sum().setDefaultProjection(native).gte(2)
    image = (persistent.reduceResolution(ee.Reducer.max(), maxPixels=32).reproject(grid)
             .unmask(0, False).rename(MASK).toByte())
    meta = {"asset": ASSET, "baseline_years": YEARS, "required_permanent_water_years": 2,
            "definition": "Distance to center of nearest 3-by-3 native pixel block containing persistent water.",
            "output_grid_transform": transform, "cap_m": LIMIT_M}
    for site in ROSTERS:
        points = locations(site)
        row, col = native_indices(points, transform)
        groups = list(points.assign(row=row, col=col).groupby([row // BLOCK, col // BLOCK]))
        cache = HERE / "water" / f"{site}_tiles"
        cache.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=10) as pool:
            jobs = [pool.submit(distance, group, image, transform, cache / f"{r}_{c}.csv")
                    for (r, c), group in groups]
            values = pd.concat([job.result() for job in jobs]).sort_index()
        assert values.between(0, LIMIT_M).all()
        ids = values.nsmallest(min(60, len(values))).index
        check = points.loc[ids].copy()
        check.index.name = "rid"
        direct = point_values(image, grid, [MASK], check).reindex(ids)
        assert direct[MASK].between(0, 1).all()
        save_layer(site, "water", points, values, {**meta, "within_cap": int(values.lt(LIMIT_M).sum())})


if __name__ == "__main__":
    main()
