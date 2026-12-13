"""Sample the neighborhood share of GAIA cells classified impervious by 2017."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
FEATURE = "impervious_fraction_300m_2017"
ASSET = "Tsinghua/FROM-GLC/GAIA/v10"
RADIUS_M = 300
SNAPSHOT_YEAR = 2017
OUT = HERE / "sampled"

sys.path.insert(0, str(WORK / "locked_transfer"))
from benchmark_locked import DEFAULT_INDIA, digest
from extract_common import fetch_chunk, point_values, save_csv


def fetch(image, grid, points, path):
    for attempt in range(3):
        try:
            return fetch_chunk(image, grid, [FEATURE], points, path)
        except ee.EEException:
            if attempt == 2:
                raise
            time.sleep(3 * 2**attempt)


def built_fraction_image():
    indexed = ee.Image(ASSET).select("change_year_index")
    snapshot = indexed.gte(2019 - SNAPSHOT_YEAR).unmask(0, False)
    impervious = snapshot.toFloat().focalMean(radius=RADIUS_M, kernelType="circle", units="meters")
    return impervious.rename(FEATURE), indexed.projection()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    ee.Initialize(project=args.project)
    ee.data.setDeadline(180_000)
    impervious, grid = built_fraction_image()
    source = pd.read_csv(DEFAULT_INDIA, usecols=["event", "lon", "lat"])
    assert len(source) == 32_000 and np.isfinite(source[["lon", "lat"]]).to_numpy().all()
    source.index.name = "rid"
    ordered = source.sort_values(["event", "lon", "lat"])
    coordinates = ordered[["lon", "lat"]]
    print(f"Sampling {len(source):,} locations on the GAIA grid (nominal {grid.nominalScale().getInfo():.1f} m).",
          flush=True)

    chunk_size = 1600
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(fetch, impervious, grid, coordinates.iloc[i:i + chunk_size],
                             OUT / f"india_{i:05}.csv") for i in range(0, len(source), chunk_size)]
        values = pd.concat([task.result() for task in tasks]).sort_index()
    assert values.index.equals(source.index) and values[FEATURE].between(0, 1).all()
    assert values[FEATURE].nunique() > 2 and values[FEATURE].gt(0).any()

    subset = source.groupby("event").sample(n=16, random_state=42)
    check = point_values(impervious, grid, [FEATURE], subset)
    assert check.index.is_unique and set(check.index) == set(subset.index)
    np.testing.assert_allclose(check[FEATURE], values.loc[check.index, FEATURE], rtol=0, atol=1e-7)
    path = OUT / "india_built_fraction.csv"
    save_csv(values, path)
    (OUT / "metadata.json").write_text(json.dumps({
        "asset": ASSET, "band": "change_year_index", "snapshot_year": SNAPSHOT_YEAR,
        "neighborhood_radius_m": RADIUS_M, "native_grid": grid.getInfo(),
        "definition": "Mean of 30 m cells mapped as artificially impervious by 2017 within a 300 m circular "
                      "neighborhood, treating cells without a mapped transition by 2017 as zero.",
        "input_sha256": digest(DEFAULT_INDIA), "feature_sha256": digest(path), "rows": len(values),
        "direct_resample_rows": len(subset),
    }, indent=2) + "\n")
    print(values[FEATURE].groupby(source.event).agg(["count", "mean", "min", "max"]).to_string(), flush=True)


if __name__ == "__main__":
    main()
