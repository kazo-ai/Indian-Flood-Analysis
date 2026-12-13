"""Ratio of mean annual wettest three-day rain to mean annual total rain."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import ee
import numpy as np
import pandas as pd
from features import HERE, ROSTERS, WORK, locations, save_layer
from extract_common import native_indices

PREVIOUS = WORK / "rainfall_ablation"
sys.path.insert(0, str(PREVIOUS))
from rainfall import BAND, DATASET, YEARS, download_year


def fetch():
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    collection = ee.ImageCollection(DATASET).select(BAND).filterDate("2008-01-01", "2018-01-01")
    dates = pd.to_datetime(collection.aggregate_array("system:time_start").getInfo(), unit="ms")
    assert dates.sort_values().equals(pd.date_range("2008-01-01", "2017-12-31"))
    grid = collection.first().projection().getInfo()
    keys = ["row", "col"]
    by_year = ["year", *keys]
    cached = []
    for existing in ["rainfall", "external_rainfall"]:
        meta = json.loads((PREVIOUS / existing / "metadata.json").read_text())
        assert meta["native_grid"] == grid and meta["years"] == list(YEARS)
        assert meta["dataset"] == DATASET and meta["band"] == BAND
        cached.append(pd.read_csv(PREVIOUS / existing / "annual_cells.csv"))
    existing = pd.concat(cached, ignore_index=True).drop_duplicates(by_year)
    rosters = {}
    for name in ROSTERS:
        points = locations(name)
        r, c = native_indices(points, grid["transform"])
        rosters[name] = points.assign(row=r, col=c)
    cells = pd.concat([p[keys] for p in rosters.values()], ignore_index=True).drop_duplicates().sort_values(keys)
    required = cells.merge(existing[keys].drop_duplicates(), how="left", indicator=True)
    need = required.loc[required._merge.eq("left_only"), keys].copy()
    need["region"] = "grid_" + (need.row // 40).astype(str) + "_" + (need.col // 40).astype(str)
    cache = HERE / "rain/yearly"
    cache.mkdir(exist_ok=True)
    print("New and total ERA5 cells", len(need), len(cells), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(download_year, collection, year, grid["crs"], grid["transform"], group, cache)
                 for _, group in need.groupby("region") for year in YEARS]
        added = [task.result() for task in tasks]
    combined = pd.concat([existing, *added], ignore_index=True).merge(cells, on=keys, how="inner")
    assert len(combined) == len(YEARS) * len(cells) and not combined.duplicated(by_year).any()
    assert combined.groupby(keys).year.nunique().eq(len(YEARS)).all()
    combined.to_csv(HERE / "rain/annual_cells.csv", index=False)
    totals = combined.groupby(keys)[["max_3day_mm", "annual_total_mm"]].sum(min_count=len(YEARS))
    fraction = totals.max_3day_mm / totals.annual_total_mm.where(totals.annual_total_mm.gt(0))
    assert fraction.dropna().between(0, 1).all()
    meta = {"dataset": DATASET, "years": list(YEARS), "band": BAND, "grid": grid,
            "definition": "Sum of annual max three-day totals divided by sum of annual rain. All ten years required."}
    for name, points in rosters.items():
        values = points.join(fraction.rename("ratio"), on=keys).ratio
        save_layer(name, "rain", points, values, meta)


if __name__ == "__main__":
    fetch()
