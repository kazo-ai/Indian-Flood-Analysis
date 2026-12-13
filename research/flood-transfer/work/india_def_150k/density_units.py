"""Convert the normalized Earth Engine kernel's mean to a channel length sum."""
import os
import time
import ee
import numpy as np
import pandas as pd
from features import DENSITY, HERE, ROSTERS, digest, locations, save_layer, sample_file
from extract_common import native_indices, point_values
from drainage import ASSET, RADIUS


def convert():
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    grid = ee.Image(ASSET).select("upa").projection()
    info = grid.getInfo()
    n = ee.Image.constant(1).rename("count").reproject(grid)
    kernel = ee.Kernel.circle(RADIUS, "meters", normalize=False)
    cells = n.reduceNeighborhood(ee.Reducer.sum(), kernel, inputWeight="kernel").rename("count").reproject(grid)
    points = pd.concat([locations(site).sample(min(5, len(locations(site))), random_state=42)
                        for site in ROSTERS], ignore_index=True)
    rows, cols = native_indices(points, info["transform"])
    dx, _, x0, _, dy, y0 = info["transform"]
    points = pd.DataFrame({"lon": x0 + (cols + 0.5) * dx, "lat": y0 + (rows + 0.5) * dy})
    weights = point_values(cells, grid, ["count"], points)["count"]
    assert len(weights) == len(points) and weights.nunique() == 1 and weights.iloc[0] > 1
    count = int(weights.iloc[0])
    assert float(count) == weights.iloc[0]
    print("Grid kernel cells", count, flush=True)
    for site in ROSTERS:
        points = locations(site)
        receipt = HERE / "density" / f"{site}.json"
        for _ in range(160):
            if receipt.exists() and receipt.stat().st_size:
                break
            time.sleep(3)
        raw, _, files = sample_file(site, directory=HERE / "density", columns=[DENSITY], locations=points)
        scaled = raw[DENSITY] * count
        assert scaled.dropna().between(0, 16).all()
        save_layer(site, "density_scaled", points, scaled,
                   {"asset": ASSET, "radius_m": RADIUS, "channel_definition_min_upstream_km2": 1,
                    "units": "km of channel per km2", "normalized_kernel_cell_count": count,
                    "validated_count_at_sample_centers": len(weights), "original_receipt_sha256": digest(files[1])})


if __name__ == "__main__":
    convert()
