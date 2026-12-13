"""Sample the same fixed 2008–2017 rainfall layer at external test locations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os

import ee
import numpy as np
import pandas as pd

from rainfall import BAND, DATASET, FEATURE, YEARS, download_year
from transfer import EXTERNAL_RAINFALL, HERE, REGIONS, WORK, digest
from extract_common import YANGON, YEOJU, points_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = EXTERNAL_RAINFALL
    cache = root / "annual_cache"
    cache.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    ee.data.setDeadline(180_000)
    collection = ee.ImageCollection(DATASET).select(BAND).filterDate("2008-01-01", "2018-01-01")
    timestamps = collection.aggregate_array("system:time_start").getInfo()
    assert pd.to_datetime(timestamps, unit="ms").sort_values().equals(pd.date_range("2008-01-01", "2017-12-31"))
    grid = collection.first().projection().getInfo()
    previous = json.loads((HERE / "rainfall/metadata.json").read_text())
    assert grid == previous["native_grid"] and previous["dataset"] == DATASET and previous["years"] == list(YEARS)
    scale_x, _, origin_x, _, scale_y, origin_y = grid["transform"]
    keys = ["region", "row", "col"]
    roster = {}
    for name in REGIONS:
        if name == "sylhet":
            points = pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=["lon", "lat"])
        else:
            points = points_for(name, YEOJU, YANGON)[["lon", "lat"]]
        assert np.isfinite(points).to_numpy().all() and points.index.equals(pd.RangeIndex(len(points)))
        points.index.name = "rid"
        roster[name] = points.assign(
            region=name,
            row=np.floor((points.lat - origin_y) / scale_y).astype(int),
            col=np.floor((points.lon - origin_x) / scale_x).astype(int),
        )
    cells = pd.concat([p[keys].drop_duplicates() for p in roster.values()], ignore_index=True).sort_values(keys)
    print(f"Downloading the daily record for {len(cells)} native climate cells.", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(download_year, collection, year, grid["crs"], grid["transform"], cells, cache)
                 for year in YEARS]
        annual = pd.concat([task.result() for task in tasks], ignore_index=True).sort_values(["year", *keys])
    assert len(annual) == len(cells) * len(YEARS) and not annual.duplicated(["year", *keys]).any()
    summary = annual.groupby(keys).max_3day_mm.agg(["mean", "count"])
    climate = summary["mean"].where(summary["count"].eq(len(YEARS))).rename(FEATURE)
    annual.to_csv(root / "annual_cells.csv", index=False)
    hashes, counts = {}, {}
    for name, points in roster.items():
        values = points.join(climate, on=keys)[[FEATURE]]
        assert values.index.equals(points.index) and values[FEATURE].dropna().gt(0).all()
        path = root / f"{name}.csv"
        values.to_csv(path)
        hashes[name] = digest(path)
        counts[name] = dict(rows=len(values), missing=int(values[FEATURE].isna().sum()))
        print(name, counts[name], flush=True)
    (root / "metadata.json").write_text(json.dumps({
        "dataset": DATASET, "band": BAND, "years": list(YEARS), "native_grid": grid,
        "definition": previous["definition"], "rows_by_site": counts, "features_sha256": hashes,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
