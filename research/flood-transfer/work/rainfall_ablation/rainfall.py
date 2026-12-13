"""Extract ERA5-Land annual maximum three-day rainfall before India events."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import ee
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INDIA = HERE.parent / "repo/data/processed/flood_dataset.csv"
DATASET = "ECMWF/ERA5_LAND/DAILY_AGGR"
BAND = "total_precipitation_sum"
YEARS = range(2008, 2018)
FEATURE = "mean_annual_max_3day_rain_mm"
MISSING = -9999


def download_year(collection, year, crs, transform, cells, out):
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    days = [date.strftime("d%Y%m%d") for date in dates]
    image = (collection.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
             .sort("system:time_start").toBands().rename(days).toFloat().unmask(MISSING, False))
    scale_x, _, origin_x, _, scale_y, origin_y = transform
    pieces = []
    for region, group in cells.groupby("region", sort=False):
        path = out / f"{region}_{year}.csv"
        if path.exists():
            cached = pd.read_csv(path)
            assert cached[["row", "col"]].equals(group[["row", "col"]].reset_index(drop=True))
            pieces.append(cached)
            continue
        row = group.row.to_numpy()
        col = group.col.to_numpy()
        row0, col0 = int(row.min()), int(col.min())
        grid = {
            "dimensions": {"width": int(col.max()) - col0 + 1, "height": int(row.max()) - row0 + 1},
            "affineTransform": {"scaleX": scale_x, "scaleY": scale_y, "shearX": 0, "shearY": 0,
                                "translateX": origin_x + col0 * scale_x,
                                "translateY": origin_y + row0 * scale_y},
            "crsCode": crs,
        }
        request = {"expression": image, "bandIds": days, "fileFormat": "NUMPY_NDARRAY", "grid": grid}
        for attempt in range(3):
            try:
                raw = ee.data.computePixels(request)[row - row0, col - col0]
                break
            except (ee.EEException, OSError):
                if attempt == 2:
                    raise
                time.sleep(3 * 2**attempt)
        assert list(raw.dtype.names) == days
        values = np.stack([raw[day] for day in days], axis=1).astype(np.float64)
        valid = (values != MISSING).all(axis=1) & np.isfinite(values).all(axis=1)
        rainfall = np.maximum(values[valid], 0) * 1000
        max_three = (rainfall[:, :-2] + rainfall[:, 1:-1] + rainfall[:, 2:]).max(axis=1)
        assert (max_three <= rainfall.sum(axis=1)).all()
        piece = group.assign(year=year, max_3day_mm=np.nan, annual_total_mm=np.nan)
        piece.loc[valid, "max_3day_mm"] = max_three
        piece.loc[valid, "annual_total_mm"] = rainfall.sum(axis=1)
        temporary = path.with_suffix(".tmp")
        piece.to_csv(temporary, index=False)
        temporary.replace(path)
        pieces.append(piece)
        print(f"{region} {year}: {valid.sum()}/{len(valid)} cells with a complete year", flush=True)
    return pd.concat(pieces, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = HERE / "rainfall"
    out.mkdir(exist_ok=True)
    ee.Initialize(project=args.project)
    ee.data.setDeadline(180_000)
    collection = ee.ImageCollection(DATASET).select(BAND).filterDate("2008-01-01", "2018-01-01")
    dates = pd.to_datetime(collection.aggregate_array("system:time_start").getInfo(), unit="ms").sort_values()
    assert dates.equals(pd.date_range("2008-01-01", "2017-12-31"))
    info = collection.first().projection().getInfo()
    scale_x, shear_x, origin_x, shear_y, scale_y, origin_y = info["transform"]
    assert info["crs"] == "EPSG:4326" and shear_x == shear_y == 0 and scale_x > 0 and scale_y < 0
    points = pd.read_csv(INDIA, usecols=["event", "lon", "lat"])
    points.index.name = "rid"
    points["region"] = points.event.str.split("_").str[0]
    points["col"] = np.floor((points.lon - origin_x) / scale_x).astype(int)
    points["row"] = np.floor((points.lat - origin_y) / scale_y).astype(int)
    keys = ["region", "row", "col"]
    cells = points[keys].drop_duplicates().sort_values(keys)
    print(f"Fetching {len(cells)} cells at the native ERA5-Land grid for 2008–2017.", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(download_year, collection, year, info["crs"], info["transform"], cells, out)
                 for year in YEARS]
        annual = pd.concat([task.result() for task in tasks], ignore_index=True).sort_values(["year", *keys])
    assert len(annual) == len(cells) * len(YEARS) and not annual.duplicated(["year", *keys]).any()
    summary = annual.groupby(keys).max_3day_mm.agg(["mean", "count"])
    climate = summary["mean"].where(summary["count"].eq(len(YEARS))).rename(FEATURE)
    mapped = points.join(climate, on=keys)[[FEATURE]]
    assert mapped.index.equals(points.index) and mapped[FEATURE].notna().any()
    annual.to_csv(out / "annual_cells.csv", index=False)
    mapped.to_csv(out / "india_extra_predictor.csv")
    (out / "metadata.json").write_text(json.dumps({
        "dataset": DATASET, "band": BAND, "years": list(YEARS), "native_grid": info,
        "definition": "Mean of the annual maximum 3-consecutive-day precipitation totals, in mm. "
                      "Windows stay within each calendar year. Negative daily totals are set to zero. "
                      "All ten complete years are required. Native-grid cell sampled at each point.",
        "rainfall_cells": len(cells), "missing_india_rows": int(mapped[FEATURE].isna().sum()),
    }, indent=2) + "\n")
    print(mapped[FEATURE].describe().to_string(), flush=True)


if __name__ == "__main__":
    main()
