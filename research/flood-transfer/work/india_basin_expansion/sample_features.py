"""Sample the original 15-predictor definitions at the new basin label cells."""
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

from prepare_points import COHORTS, SAMPLES

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "locked_transfer"))
from benchmark_locked import DEFAULT_INDIA, digest
from extract_common import ALL, extra_predictors, fetch_chunk, point_values, predictors, save_csv


def sample_with_retry(image, grid, points, destination):
    for attempt in range(3):
        try:
            return fetch_chunk(image, grid, ALL, points, destination)
        except ee.EEException:
            if attempt == 2:
                raise
            time.sleep(3 * 2**attempt)


def sample_event_features(events, samples, workers=5, project="flood-20-25-india"):
    ee.Initialize(project=project)
    ee.data.setDeadline(180_000)
    base, grid = predictors()
    image = base.addBands(extra_predictors()).select(ALL)
    cache = samples / "feature_cache"
    cache.mkdir(exist_ok=True)

    old = pd.read_csv(DEFAULT_INDIA, usecols=["lon", "lat", "event"]).groupby("event").sample(6, random_state=42)
    reference = (pd.read_csv(WORK / "laos_shared/sampled/india.csv", index_col="rid")
                 .join(pd.read_csv(WORK / "locked_transfer/sampled/india.csv", index_col="rid")))[ALL]
    fresh = point_values(image, grid, ALL, old).reindex(old.index)
    np.testing.assert_allclose(fresh, reference.loc[old.index], rtol=1e-7, atol=1e-6, equal_nan=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        submitted = {}
        for event in events:
            labels = samples / f"{event}_labels.csv"
            locations = pd.read_csv(labels, index_col="rid", usecols=["rid", "lon", "lat"])
            sorted_points = locations.sort_values(["lon", "lat"])
            groups = [sorted_points.iloc[i:i + 1200] for i in range(0, len(locations), 1200)]
            tasks = [pool.submit(sample_with_retry, image, grid, points, cache / f"{event}_{i:03}.csv")
                     for i, points in enumerate(groups)]
            submitted[event] = (labels, locations, tasks)

        for event, (labels, locations, tasks) in submitted.items():
            table = pd.concat([task.result() for task in tasks]).sort_index()
            assert table.index.equals(locations.index) and table.notna().any(axis=0).all()
            path = samples / f"{event}.csv"
            save_csv(table, path)
            meta = {"feature_sha256": digest(path), "label_sha256": digest(labels), "rows": len(table),
                    "original_points_resampled": len(old),
                    "missing_by_feature": {name: int(n) for name, n in table.isna().sum().items() if n}}
            (samples / f"{event}_features.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"{event}: {meta}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", nargs="+", choices=COHORTS)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    args = parser.parse_args()
    sample_event_features(args.events, SAMPLES, args.workers, args.project)


if __name__ == "__main__":
    main()
