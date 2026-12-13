"""Audit unused Indian flood and dry samples against predeclared terrain screens."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
from design import PROFILES, TERRAIN

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
GAP_M = 100
PAIR_M = 8000

sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_rivers import ROSTERS

PROJECT = Transformer.from_crs(4326, 7755, always_xy=True)


def xy(points):
    return np.column_stack(PROJECT.transform(points.lon.to_numpy(), points.lat.to_numpy()))


def original_locations():
    rows = pd.concat([pd.read_csv(WORK / path, usecols=["lon", "lat"]) for path in ROSTERS], ignore_index=True)
    assert len(rows) == 150_000
    return rows


def cached_samples():
    parts = []
    for folder in sorted(WORK.glob("*/samples")) + [WORK / "india_17_learning_curve/fresh"]:
        for label_path in sorted(folder.glob("*_labels.csv")):
            key = label_path.stem.removesuffix("_labels")
            features_path = label_path.with_name(key + ".csv")
            if not features_path.exists():
                continue
            y = pd.read_csv(label_path)
            x = pd.read_csv(features_path)
            if not set(TERRAIN).issubset(x) or not {"rid", "lon", "lat", "flooded"}.issubset(y) or "rid" not in x:
                continue
            columns = y.columns.intersection(["rid", "lon", "lat", "flooded", "region", "source_row", "source_col"])
            rows = y[list(columns)].merge(x[["rid", *TERRAIN]], on="rid", validate="one_to_one")
            parts.append(rows.assign(event=key, source=label_path.relative_to(WORK).as_posix()))
    reviewed = [
        ("laos_terrain_search/green_flood_pair_search/matched_india_green_flood_pairs.csv", "Kerala green-terrain review"),
        ("laos_terrain_search/wainganga_label_review/matched_wainganga_samples.csv", "Wainganga independent review"),
    ]
    for path, name in reviewed:
        rows = pd.read_csv(WORK / path)
        if "event" not in rows:
            rows["event"] = "wainganga_2022"
        parts.append(rows[["lon", "lat", "flooded", "event", *TERRAIN]].assign(source=path, region=name))
    return pd.concat(parts, ignore_index=True)


def terrain_mask(rows, profile):
    match = np.ones(len(rows), dtype=bool)
    for name, (low, high) in PROFILES[profile].items():
        match &= rows[name].between(low, high)
    return match


def count_near_dry(wet, dry):
    if wet.empty or dry.empty:
        return 0
    distances, _ = cKDTree(xy(dry)).query(xy(wet), k=1, distance_upper_bound=PAIR_M)
    return int(np.isfinite(distances).sum())


def audit():
    candidates = cached_samples()
    original = cKDTree(xy(original_locations()))
    distance, _ = original.query(xy(candidates), k=1)
    # Exclude repeated coordinates and conflicting labels before counting either class.
    candidates = candidates.assign(lon_key=candidates.lon.round(7), lat_key=candidates.lat.round(7))
    distinct = candidates.groupby(["lon_key", "lat_key"]).flooded.transform("nunique").eq(1)
    verified_geometry = candidates.loc[distinct & (distance >= GAP_M)].drop_duplicates(["lon_key", "lat_key"])
    audit_rows = []
    for profile in PROFILES:
        eligible = verified_geometry.loc[terrain_mask(verified_geometry, profile)]
        for event, rows in eligible.groupby("event", sort=True):
            wet, dry = rows.loc[rows.flooded.eq(1)], rows.loc[rows.flooded.eq(0)]
            near = count_near_dry(wet, dry)
            hard = wet.slope.ge(4) & wet.hand.ge(5) & wet.ndvi.ge(.70)
            audit_rows.append(dict(profile=profile, event=event, wet_rows=len(wet), dry_rows=len(dry),
                                   wet_near_matching_dry=near, pair_upper_bound=min(near, len(dry)),
                                   green_raised_wet_rows=int(hard.sum())))
    tally = pd.DataFrame(audit_rows)
    tally.to_csv(HERE / "cached_event_capacity.csv", index=False)
    print(f"{len(candidates):,} labeled samples screened from {candidates.event.nunique()} cached Indian events.")
    print(tally.groupby("profile").sum(numeric_only=True).to_string())


if __name__ == "__main__":
    audit()
