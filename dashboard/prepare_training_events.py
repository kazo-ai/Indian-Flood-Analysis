"""Summarize the seven archived rosters behind the released 150k models."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPANSIONS = {
    38_082: "india_basin_expansion",
    46_988: "more_india_events",
    63_186: "india_events_round3",
    81_922: "india_events_round4",
    100_000: "india_events_100k",
    150_000: "india_events_150k",
}
FIRST_EXPANSION_SOURCES = {
    "saurashtra_2015": "Global Flood Database (DFO 4265)",
    "chennai_2015": "Global Flood Database (DFO 4309)",
    "odisha_2020": "Sentinel-1 flood grid (Mondal et al.)",
}


def summarize(points, metadata, stage):
    groups = points.groupby("event", sort=False).agg(
        rows=("flooded", "size"), flood=("flooded", "sum"),
        longitude=("lon", "median"), latitude=("lat", "median"),
    )
    result = groups.join(metadata.set_index("event"), validate="one_to_one")
    if result[["study_area", "label_window", "label_source"]].isna().any().any():
        raise ValueError(f"Missing event metadata for the {stage:,}-row stage")
    if "retained_rows" in result:
        np.testing.assert_array_equal(result.rows, result.pop("retained_rows"))
    result["non_flood"] = result.rows - result.flood
    result["stage_rows"] = stage
    result["longitude"] = result.longitude.round(4)
    result["latitude"] = result.latitude.round(4)
    return result.reset_index()


def event_inventory(work, training_snapshot):
    fields = ["event", "lon", "lat", "flooded"]
    original = pd.read_csv(work / "repo/data/processed/flood_dataset.csv", usecols=fields)
    config = ast.parse((ROOT / "config.py").read_text())
    events = next(ast.literal_eval(node.value) for node in config.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "EVENTS" for target in node.targets))
    original_meta = pd.DataFrame([
        {"event": event, "study_area": event.split("_")[0].title(),
         "label_window": " to ".join(settings["flood"]), "label_source": "Sentinel-1"}
        for event, settings in events.items()
    ])
    rosters = [original]
    summaries = [summarize(original, original_meta, 32_000)]

    for stage, directory in EXPANSIONS.items():
        source = work / directory / "results"
        if stage == 38_082:
            points = pd.read_csv(source / "new_basin_training_roster.csv", usecols=fields)
            meta = pd.read_csv(source / "new_basin_samples.csv").rename(
                columns={"region": "study_area", "dates": "label_window", "points": "retained_rows"},
            )
            meta["label_source"] = meta.event.map(FIRST_EXPANSION_SOURCES)
        else:
            points = pd.read_csv(source / "new_india_training_roster.csv", usecols=fields)
            meta = pd.read_csv(source / "new_india_basins.csv", dtype={"dfo_id": str}).rename(
                columns={"region": "study_area", "catalog_dates": "label_window"},
            )
            meta = meta.loc[meta.retained_rows.gt(0)].copy()
            meta["label_source"] = meta.dfo_id.map(
                lambda value: value if value == "Sentinel-1" else f"Global Flood Database (DFO {int(float(value))})",
            )
        columns = ["event", "study_area", "label_window", "label_source", "retained_rows"]
        summaries.append(summarize(points, meta[columns], stage))
        rosters.append(points)

    result = pd.concat(summaries, ignore_index=True)
    points = pd.concat(rosters, ignore_index=True)
    receipt = json.loads((work / "river_predictor_trial/sampled/india.json").read_text())
    coordinates = points[["lon", "lat"]].to_numpy(dtype="<f8").tobytes()
    if hashlib.sha256(coordinates).hexdigest() != receipt["coordinate_sha256"]:
        raise ValueError("Roster coordinates differ from the archived 150k predictor sampling receipt")
    manifest = json.loads((ROOT / "research/flood-transfer/models.json").read_text())
    with training_snapshot.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != manifest["training_snapshot"]["sha256"]:
        raise ValueError("Training snapshot differs from the released model manifest")
    labels = pd.read_csv(training_snapshot, usecols=["flood"]).flood
    np.testing.assert_array_equal(points.flooded, labels)
    np.testing.assert_array_equal(result.flood, result.non_flood)
    np.testing.assert_array_equal(result.groupby("stage_rows").rows.sum().cumsum(), [32_000, *EXPANSIONS])
    if not result.event.is_unique or len(result) != 45:
        raise ValueError("Expected 45 unique training event groups")
    return result[["event", "study_area", "label_window", "label_source", "stage_rows",
                   "rows", "flood", "non_flood", "longitude", "latitude"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Directory with the archived point rosters")
    parser.add_argument("--training-snapshot", required=True, type=Path, help="Locked india_150k.csv.gz")
    args = parser.parse_args()
    event_inventory(args.work, args.training_snapshot).to_csv(ROOT / "dashboard/data/india_training_events.csv", index=False)
