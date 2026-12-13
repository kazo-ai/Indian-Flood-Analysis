"""Sample two MERIT Hydro neighborhood predictors on the fixed rosters."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import ee
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLED = HERE / "sampled"
COLUMNS = ["low_hand_fraction_1km", "max_log_upstream_area_1km"]
ASSET = "MERIT/Hydro/v1_0_1"
PLACES = ("laos", "yangon", "yeoju", "sylhet")
ROSTERS = [
    "repo/data/processed/flood_dataset.csv",
    "india_basin_expansion/results/new_basin_training_roster.csv",
    "more_india_events/results/new_india_training_roster.csv",
    "india_events_round3/results/new_india_training_roster.csv",
    "india_events_round4/results/new_india_training_roster.csv",
    "india_events_100k/results/new_india_training_roster.csv",
    "india_events_150k/results/new_india_training_roster.csv",
]
sys.path.insert(0, str(WORK / "locked_transfer"))
from extract_common import YANGON, YEOJU, dense_tile, native_indices, point_values, points_for, save_csv


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def points_for_trial(place):
    if place == "india":
        return pd.concat([pd.read_csv(WORK / path, usecols=["lon", "lat"]) for path in ROSTERS], ignore_index=True)
    if place == "sylhet":
        return pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=["lon", "lat"])
    return points_for(place, YEOJU, YANGON)[["lon", "lat"]]


def coordinate_digest(points):
    return hashlib.sha256(points[["lon", "lat"]].to_numpy(dtype="<f8").tobytes()).hexdigest()


def build_layers():
    hydro = ee.Image(ASSET)
    hand = hydro.select("hnd")
    upa = hydro.select("upa")
    native = hand.projection()
    low = (hand.lte(5).toFloat().focalMean(radius=1000, kernelType="circle", units="meters")
           .updateMask(hand.mask()).rename(COLUMNS[0]))
    catchment = (upa.max(0).add(1).log().focalMax(radius=1000, kernelType="circle", units="meters")
                 .updateMask(upa.mask()).rename(COLUMNS[1]))
    return low.addBands(catchment).reproject(native).toFloat(), native


def fetch_block(pixels, grid, transform, cells, path, columns):
    for attempt in range(3):
        try:
            part = dense_tile(pixels, grid, transform, columns, cells, path)
            assert part.index.is_unique and set(part.index) == set(cells.index)
            return part
        except ee.EEException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def sample_place(place, image, grid, info, *, columns=COLUMNS, directory=SAMPLED, tile_size=384,
                 layer_metadata=None, locations=None):
    points = points_for_trial(place) if locations is None else locations
    output = directory / f"{place}.csv"
    manifest = directory / f"{place}.json"
    coordinates = coordinate_digest(points)
    if output.exists() and manifest.exists():
        cached = json.loads(manifest.read_text())
        if cached["coordinate_sha256"] == coordinates and cached["feature_sha256"] == digest(output):
            print(f"{place}: reusing verified samples", flush=True)
            return

    transform, crs = info["transform"], info["crs"]
    row, col = native_indices(points, transform)
    cells = pd.DataFrame({"row": row, "col": col, "tile_row": row // tile_size, "tile_col": col // tile_size},
                         index=points.index)
    grouped = list(cells.groupby(["tile_row", "tile_col"], sort=True))
    cache = directory / f"{place}_tiles_{tile_size}_{coordinates[:12]}"
    cache.mkdir(exist_ok=True)
    pixels = image.unmask(-99999, False)
    print(f"{place}: {len(points):,} locations across {len(grouped)} tiles", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = [pool.submit(fetch_block, pixels, crs, transform, chunk, cache / f"tile_{r}_{c}.csv", columns)
                for (r, c), chunk in grouped]
        values = pd.concat([job.result() for job in jobs]).sort_index()
    assert values.index.equals(points.index) and list(values.columns) == columns

    # Check tile values against point samples at cell centers.
    check = cells.sample(min(64, len(points)), random_state=41)
    dx, _, x0, _, dy, y0 = transform
    centers = pd.DataFrame({"lon": x0 + (check.col + .5) * dx, "lat": y0 + (check.row + .5) * dy}, index=check.index)
    direct = point_values(image, grid, columns, centers).reindex(check.index)
    np.testing.assert_allclose(values.loc[check.index], direct, rtol=1e-6, atol=1e-6, equal_nan=True)
    if layer_metadata is None:
        assert values[COLUMNS[0]].dropna().between(0, 1).all() and values[COLUMNS[1]].dropna().ge(0).all()
        layer_metadata = {"asset": ASSET, "radius_m": 1000, "height_cutoff_m": 5}
    save_csv(values, output)
    meta = {**layer_metadata, "grid": info, "columns": columns, "rows": len(points),
            "coordinate_sha256": coordinates, "feature_sha256": digest(output),
            "verified_direct_point_samples": len(check), "missing": values.isna().sum().to_dict()}
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{place}: {meta['missing']} missing cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("places", nargs="+", choices=("india", *PLACES))
    args = parser.parse_args()
    SAMPLED.mkdir(exist_ok=True)
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    image, grid = build_layers()
    info = grid.getInfo()
    for place in args.places:
        sample_place(place, image, grid, info)
