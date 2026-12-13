"""Build a balanced 50,000-row India supplement from documented event grids."""
import argparse
import json
import os
import sys
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from sklearn.neighbors import BallTree

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = HERE / "data"
FRESH = HERE / "fresh"
NEIGHBORHOOD = HERE / "neighborhood"
COORDINATES = ["lat", "lon"]
SOURCE_COORDINATES = ["source_row", "source_col"]
TOTAL_PER_CLASS = 25_000
PER_CLASS_TO_SAMPLE = 1_400
EXCLUDE = {"barak_2022", "tripura_2024"}
FRESH_EVENTS = {
    "wainganga_2022", "rapti_2022", "upper_brahmaputra_2024", "subarnarekha_2024",
    "beas_2023", "budameru_2024", "middle_mahanadi_2022", "pennar_2025", "buxar_2025",
    "tinsukia_2020", "mathura_2023", "murshidabad_2000", "hugli_east_2007",
    "ganga_bhagalpur_2024", "laksar_2023", "damodar_2017",
}

sys.path[:0] = [str(WORK / "river_predictor_trial"), str(WORK / "india_basin_expansion")]
from sample_rivers import ROSTERS, build_layers, digest, sample_place
from sample_features import sample_event_features
from prepare_points import gfd_masks
from benchmark_locked import GROUPS, load_features


def rosters():
    return [pd.read_csv(WORK / path, float_precision="round_trip") for path in ROSTERS]


def source_events(roster_tables):
    for path, roster in zip(ROSTERS[2:], roster_tables[2:]):
        for event, rows in roster.groupby("event", sort=True):
            if event not in EXCLUDE:
                yield WORK / Path(path).parts[0], event, rows


def location_keys(points):
    return pd.MultiIndex.from_frame(points[COORDINATES].round(9))


def label_masks(grid, receipt):
    basin = receipt["hydrobasins_main_basin"]
    geography = (grid["in_india"] == 1) & (grid["main_basin"] == basin)
    if "hydrobasins_subbasin" in receipt:
        geography &= grid["subbasin"] == receipt["hydrobasins_subbasin"]
    if "valid_fraction" in grid:
        valid = geography & (grid["valid_fraction"] >= .8)
        flood, dry = valid & (grid["new_water_fraction"] >= .5), valid & (grid["dry_fraction"] >= .8)
        near, far = 5, 40
    else:
        flood, dry = gfd_masks(grid, geography)
        near, far = 2, 16
    distance = distance_transform_edt(~flood)
    return {0: dry & (distance >= near) & (distance <= far), 1: flood}


def write_fresh_labels():
    tables = rosters()
    seen = location_keys(pd.concat(tables, ignore_index=True))
    rng = np.random.default_rng(347)
    tally = []
    for i, roster_path in enumerate(ROSTERS[2:], start=2):
        roster = tables[i]
        folder = WORK / Path(roster_path).parts[0]
        prior = pd.concat(tables[:i], ignore_index=True)[COORDINATES]
        tree = BallTree(np.deg2rad(prior.to_numpy()), metric="haversine")
        for event in sorted(FRESH_EVENTS.intersection(roster.event)):
            original = folder / "samples" / f"{event}_labels.csv"
            archived = pd.read_csv(original)
            metadata = json.loads(original.with_suffix(".json").read_text())
            source = folder / "source" / f"{event}.npz"
            with np.load(source) as grid:
                masks = label_masks(grid, metadata)
            dx, _, x0, _, dy, y0 = metadata["transform"]
            candidates = {}
            for label, mask in masks.items():
                mask[archived.source_row, archived.source_col] = False
                row, col = np.nonzero(mask)
                tab = pd.DataFrame(dict(lon=x0 + (col + .5) * dx, lat=y0 + (row + .5) * dy,
                                        source_row=row, source_col=col, flooded=label))
                tab = tab.loc[~location_keys(tab).isin(seen)]
                if len(tab):
                    nearest = tree.query(np.deg2rad(tab[COORDINATES].to_numpy()), k=1)[0].ravel() * 6371.0088
                    tab = tab.loc[nearest >= 50]
                candidates[label] = tab
            count = min(PER_CLASS_TO_SAMPLE, *(len(part) for part in candidates.values()))
            assert count > 0, event
            points = pd.concat([tab.iloc[rng.choice(len(tab), count, replace=False)] for tab in candidates.values()])
            points = points.sort_values(SOURCE_COORDINATES).reset_index(drop=True)
            points.index.name = "rid"
            points["event"] = event
            points["region"] = metadata["region"]
            points["hydrobasins_main_basin"] = metadata["hydrobasins_main_basin"]
            seen = seen.append(location_keys(points))
            points.to_csv(FRESH / f"{event}_labels.csv")
            tally.append(dict(event=event, source=source.relative_to(WORK), source_sha256=digest(source),
                              previously_extracted=original.relative_to(WORK), eligible_dry=len(candidates[0]),
                              eligible_flood=len(candidates[1]), sampled_per_class=count))
            print(f"{event}: {2 * count:,} previously unsampled cells", flush=True)
    assert FRESH_EVENTS == {row["event"] for row in tally}
    pd.DataFrame(tally).to_csv(DATA / "fresh_selection.csv", index=False)


def make_candidates(label_path, retained):
    all_points = pd.read_csv(label_path, index_col="rid", float_precision="round_trip")
    event = all_points.event.iloc[0]
    receipt = json.loads((label_path.parent / f"{event}_features.json").read_text())
    assert receipt["label_sha256"] == digest(label_path)
    assert receipt["feature_sha256"] == digest(label_path.parent / f"{event}.csv")
    assert receipt["rows"] == len(all_points)
    features = load_features(event, label_path.parent)[GROUPS[15]]
    assert all_points.index.equals(features.index)
    use = features.notna().all(axis=1) & ~all_points.index.isin(retained)
    points = all_points.loc[use].copy()
    points["source_rid"] = points.index
    points["origin"] = "new_extraction" if label_path.parent == FRESH else "cached_unused"
    return points.join(features.loc[use])


def assemble():
    tables = rosters()
    seen = location_keys(pd.concat(tables, ignore_index=True))
    events = {}
    for folder, event, retained in source_events(tables):
        assert event not in events and retained.rid.is_unique
        prior_path = folder / "samples" / f"{event}_labels.csv"
        locators = pd.read_csv(prior_path, index_col="rid")
        np.testing.assert_array_equal(locators.loc[retained.rid, SOURCE_COORDINATES], retained[SOURCE_COORDINATES])
        candidates = [make_candidates(prior_path, retained.rid)]
        if event in FRESH_EVENTS:
            candidates.append(make_candidates(FRESH / f"{event}_labels.csv", []))
        cells = pd.concat(candidates, ignore_index=True)
        ids = location_keys(cells)
        cells = cells.loc[~ids.isin(seen) & ~ids.duplicated()].reset_index(drop=True)
        if cells.flooded.nunique() != 2:
            continue
        events[event] = cells
        seen = seen.append(location_keys(cells))
    capacity = {event: int(cells.flooded.value_counts().min()) for event, cells in events.items()}
    assert sum(capacity.values()) >= TOTAL_PER_CLASS, capacity
    remaining = TOTAL_PER_CLASS
    parts, records = [], []
    rng = np.random.default_rng(42)
    for index, event in enumerate(sorted(events, key=lambda name: (capacity[name], name))):
        count = min(capacity[event], remaining // (len(events) - index))
        remaining -= count
        cells = events[event]
        sampled = cells.groupby("flooded", sort=True).sample(count, random_state=rng)
        parts.append(sampled)
        records.append(dict(event=event, region=cells.region.iloc[0], available_per_class=capacity[event],
                            added_rows=len(sampled), cached_unused_rows=int(sampled.origin.eq("cached_unused").sum()),
                            newly_extracted_rows=int(sampled.origin.eq("new_extraction").sum())))
    supplement = pd.concat(parts, ignore_index=True)
    assert remaining == 0 and supplement.flooded.value_counts().to_dict() == {0: 25_000, 1: 25_000}
    assert location_keys(supplement).is_unique
    supplement.index.name = "rid"
    supplement["is_original"] = False
    supplement.drop(columns=GROUPS[15]).to_csv(DATA / "india_added_locations.csv")
    supplement[GROUPS[15]].to_csv(DATA / "india_added_base.csv")
    plan = pd.DataFrame(records)
    plan.to_csv(DATA / "addition_plan.csv", index=False)
    print(f"Assembled {len(supplement):,} distinct additional cells across {len(plan)} events. "
          f"{plan.newly_extracted_rows.sum():,} freshly sampled, {plan.cached_unused_rows.sum():,} cached unused.",
          flush=True)


def sample_neighborhood(project):
    ee.Initialize(project=project)
    ee.data.setDeadline(180_000)
    NEIGHBORHOOD.mkdir(exist_ok=True)
    roster = pd.read_csv(DATA / "india_added_locations.csv", index_col="rid", float_precision="round_trip")
    image, projection = build_layers()
    sample_place("india_extra", image, projection, projection.getInfo(), directory=NEIGHBORHOOD,
                 tile_size=512, locations=roster)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["labels", "predictors", "assemble", "neighborhood"])
    args = parser.parse_args()
    project = os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india")
    DATA.mkdir(exist_ok=True)
    FRESH.mkdir(exist_ok=True)
    if args.stage == "labels":
        write_fresh_labels()
    elif args.stage == "predictors":
        sample_event_features(sorted(FRESH_EVENTS), FRESH, workers=8, project=project)
    elif args.stage == "assemble":
        assemble()
    else:
        sample_neighborhood(project)
