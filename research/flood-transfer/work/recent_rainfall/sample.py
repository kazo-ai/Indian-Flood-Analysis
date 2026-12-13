"""Sample three complete UTC days of rainfall before documented flood windows."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import ee
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = HERE / "sampled"
INDIA_SOURCE = WORK / "repo/data/processed/flood_dataset.csv"
NEW_ROSTER = WORK / "india_basin_expansion/results/new_basin_training_roster.csv"
SYLHET_ROSTER = WORK / "new_country/data/test_locations.csv"
SYLHET_ARCHIVE = WORK / "new_country/data/sylhet_part1.zip"
INDIA_CONFIG = WORK / "repo/config.py"
NEW_EVENTS = WORK / "india_basin_expansion/samples"
FEATURE = "previous_3day_rainfall_mm"
DATASET = "ECMWF/ERA5_LAND/DAILY_AGGR"
BAND = "total_precipitation_sum"
MISSING = -9999


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def india_locations():
    tree = ast.parse(INDIA_CONFIG.read_text())
    settings = next(statement for statement in tree.body if isinstance(statement, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "EVENTS" for target in statement.targets))
    anchors = {event: record["flood"][0] for event, record in ast.literal_eval(settings.value).items()}
    original = pd.read_csv(INDIA_SOURCE, usecols=["lon", "lat", "event"])
    added = pd.read_csv(NEW_ROSTER, usecols=["lon", "lat", "event"])
    records = [{"path": INDIA_CONFIG.relative_to(WORK).as_posix(), "sha256": digest(INDIA_CONFIG)}]
    for event in sorted(set(added.event)):
        label_path = NEW_EVENTS / f"{event}_labels.json"
        label = json.loads(label_path.read_text())
        if "system:time_start" in label:
            anchors[event] = pd.Timestamp(label["system:time_start"], unit="ms", tz="UTC").date().isoformat()
        else:
            anchors[event] = label["dates"].split(" to ")[0]
        records.append({"path": label_path.relative_to(WORK).as_posix(), "sha256": digest(label_path)})
    points = pd.concat([original, added], ignore_index=True)
    assert len(points) == 38082 and set(points.event) == set(anchors)
    return points, anchors, records, [INDIA_SOURCE, NEW_ROSTER]


def sylhet_locations():
    points = pd.read_csv(SYLHET_ROSTER, usecols=["lon", "lat"]).assign(event="sylhet_2022")
    with ZipFile(SYLHET_ARCHIVE) as archive:
        script_name = next(name for name in archive.namelist() if name.endswith("/sentinel1_flood_mapping.js"))
        script = archive.read(script_name).decode("utf-8")
        start = re.search(r"POST_START\s*=\s*\(YEAR === 2022\)\s*\?\s*'([\d-]+)'", script).group(1)
    assert start == "2022-06-10" and len(points) == 20000
    return points, {"sylhet_2022": start}, [
        {"path": SYLHET_ARCHIVE.relative_to(WORK).as_posix(), "entry": script_name,
         "sha256": digest(SYLHET_ARCHIVE)}
    ], [SYLHET_ROSTER]


def sample_window(event, points, anchor, collection, native):
    end = date.fromisoformat(anchor)
    start = end - timedelta(days=3)
    days = collection.filterDate(start.isoformat(), end.isoformat()).sort("system:time_start")
    expected = pd.date_range(start, periods=3)
    observed = pd.to_datetime(days.aggregate_array("system:time_start").getInfo(), unit="ms")
    assert observed.equals(expected)
    dx, kx, x0, ky, dy, y0 = native["transform"]
    assert native["crs"] == "EPSG:4326" and kx == ky == 0 and dx > 0 and dy < 0
    row = np.floor((points.lat - y0) / dy).astype(int).to_numpy()
    col = np.floor((points.lon - x0) / dx).astype(int).to_numpy()
    row0, col0 = int(row.min()), int(col.min())
    grid = {
        "dimensions": {"width": int(col.max()) - col0 + 1, "height": int(row.max()) - row0 + 1},
        "affineTransform": {"scaleX": dx, "scaleY": dy, "shearX": 0, "shearY": 0,
                            "translateX": x0 + col0 * dx, "translateY": y0 + row0 * dy},
        "crsCode": native["crs"],
    }
    band_names = [f"d{day.strftime('%Y%m%d')}" for day in expected]
    daily = days.toBands().rename(band_names).toFloat().unmask(MISSING, False)
    values = ee.data.computePixels({"expression": daily, "bandIds": band_names, "grid": grid,
                                    "fileFormat": "NUMPY_NDARRAY"})[row - row0, col - col0]
    assert list(values.dtype.names) == band_names
    rain = np.column_stack([values[name] for name in band_names]).astype(np.float64)
    complete = (rain != MISSING).all(axis=1) & np.isfinite(rain).all(axis=1)
    rain[~complete] = np.nan
    total = np.maximum(rain, 0).sum(axis=1) * 1000
    data = pd.DataFrame(dict(event=event, anchor=anchor, **{FEATURE: total}), index=points.index)
    meta = {"anchor": anchor, "days": [d.date().isoformat() for d in expected],
            "rows": len(points), "missing": int((~complete).sum()),
            "native_cells": int(np.unique(np.column_stack((row, col)), axis=0).shape[0])}
    print(event, meta, flush=True)
    return data, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=["india", "sylhet"])
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    args = parser.parse_args()
    s = {"india": india_locations, "sylhet": sylhet_locations}
    points, anchors, records, paths = s[args.site]()
    assert np.isfinite(points[["lon", "lat"]]).to_numpy().all()
    points.index.name = "rid"
    ee.Initialize(project=args.project)
    ee.data.setDeadline(150_000)
    collection = ee.ImageCollection(DATASET).select(BAND)
    native = collection.first().projection().getInfo()
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {name: pool.submit(sample_window, name, group, anchors[name], collection, native)
                 for name, group in points.groupby("event")}
        done = {name: task.result() for name, task in tasks.items()}
    table = pd.concat([data for data, _ in done.values()]).sort_index()
    assert table.index.equals(points.index) and table.event.equals(points.event)
    SAMPLES.mkdir(exist_ok=True)
    path = SAMPLES / f"{args.site}.csv"
    table.to_csv(path)
    metadata = {
        "dataset": DATASET, "band": BAND, "native_grid": native, "unit": "mm",
        "window_rule": "Sum three completed UTC dates preceding the documented start of flood imagery "
                       "or event window. Negative packed daily values are capped at zero.",
        "dates": {name: meta for name, (_, meta) in done.items()},
        "sampling_rosters": {p.relative_to(WORK).as_posix(): digest(p) for p in paths},
        "anchor_sources": records, "feature_sha256": digest(path),
    }
    (SAMPLES / f"{args.site}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
