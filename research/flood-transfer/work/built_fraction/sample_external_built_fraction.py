"""Sample the same local 2017 impervious fraction at four external sites."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os

import ee
import numpy as np
import pandas as pd

from sample_built_fraction import FEATURE, HERE, OUT, WORK, built_fraction_image, digest, fetch, point_values, save_csv
from extract_common import YANGON, YEOJU, dense_tile, native_indices, points_for

REGIONS = ("laos", "yangon", "yeoju", "sylhet")


def sample_points(image, grid, points, cache, workers):
    points = points.sort_values(["lon", "lat"])
    chunk_size = 1600
    groups = [points.iloc[i:i + chunk_size] for i in range(0, len(points), chunk_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(fetch, image, grid, group, cache / f"points_{i:03}.csv")
                 for i, group in enumerate(groups)]
        return pd.concat([task.result() for task in tasks]).sort_index()


def sample_yeoju(image, grid, grid_info, points, cache, workers):
    transform = grid_info["transform"]
    row, col = native_indices(points, transform)
    tiles = points.assign(row=row, col=col).groupby([row // 256, col // 256])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(dense_tile, image, grid_info["crs"], transform, [FEATURE], cells,
                             cache / f"tile_{r}_{c}.csv") for (r, c), cells in tiles]
        values = pd.concat([task.result() for task in tasks]).sort_index()
    assert values.index.equals(points.index)
    # At exact grid boundaries the point reducer can pick the neighboring cell.
    sx, _, x0, _, sy, y0 = transform
    x, y = (points.lon - x0) / sx, (points.lat - y0) / sy
    edges = (np.abs(x - np.rint(x)) < 1e-6) | (np.abs(y - np.rint(y)) < 1e-6)
    if edges.any():
        restored = sample_points(image, grid, points.loc[edges], cache, workers)
        values.loc[restored.index, FEATURE] = restored[FEATURE]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = HERE / "external_built_fraction"
    root.mkdir(exist_ok=True)
    ee.Initialize(project=args.project)
    ee.data.setDeadline(180_000)
    image, grid = built_fraction_image()
    grid_info = grid.getInfo()
    definition = json.loads((OUT / "metadata.json").read_text())
    assert grid_info == definition["native_grid"]
    keys = ("asset", "band", "snapshot_year", "neighborhood_radius_m", "native_grid", "definition")
    metadata = {key: definition[key] for key in keys}
    counts, checksums = {}, {}

    for region in REGIONS:
        if region == "sylhet":
            points = pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=["lon", "lat"])
        else:
            points = points_for(region, YEOJU, YANGON)[["lon", "lat"]]
        assert points.index.equals(pd.RangeIndex(len(points))) and np.isfinite(points).to_numpy().all()
        points.index.name = "rid"
        cache = root / f"{region}_cache"
        cache.mkdir(exist_ok=True)
        if region == "yeoju":
            values = sample_yeoju(image, grid, grid_info, points, cache, args.workers)
        else:
            values = sample_points(image, grid, points, cache, args.workers)
        assert values.index.equals(points.index) and values[FEATURE].between(0, 1).all()
        subset = points.sample(64, random_state=42)
        direct = point_values(image, grid, [FEATURE], subset).reindex(subset.index)
        np.testing.assert_allclose(direct[FEATURE], values.loc[subset.index, FEATURE], rtol=0, atol=1e-7)
        destination = root / f"{region}.csv"
        save_csv(values, destination)
        checksums[region] = digest(destination)
        counts[region] = {"rows": len(values), "missing": int(values[FEATURE].isna().sum()),
                          "nonzero": int(values[FEATURE].gt(0).sum()), "direct_resample_rows": 64}
        print(region, counts[region], flush=True)
    metadata.update(features_sha256=checksums, rows_by_site=counts)
    temporary = root / "metadata.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(root / "metadata.json")


if __name__ == "__main__":
    main()
