"""Append terrain-screened Indian flood/dry pairs to the original 150k Model A."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ARCHIVE = WORK / "india_17_learning_curve"
RESULTS = HERE / "expanded_a"
MODEL = "A_155k_terrain"
TARGET_PAIRS = 2500
MAX_PAIR_DISTANCE = 8000
TERRAIN_LIMITS = {"elevation": 40, "slope": 4, "hand": 10, "distance_to_river": 1000}
SCREEN = {"elevation": (150, 400), "slope": (1, 20), "hand": (0, 50), "distance_to_river": (0, 2500)}
REVIEW = HERE / "wainganga_label_review"
PAIRS = REVIEW / "matched_wainganga_samples.csv"
WET_REVIEW = REVIEW / "flood_label_review.csv"

sys.path.insert(0, str(REVIEW))
from refit_a import (BASE, ORIGINAL, compare, digest, estimator, load_150k, lock_india,
                     sample_file, save_csv, sklearn)


def source_data():
    loc = ARCHIVE / "data/india_added_locations.csv"
    predictors = ARCHIVE / "data/india_added_base.csv"
    labels = pd.read_csv(loc, index_col="rid", float_precision="round_trip")
    features = pd.read_csv(predictors, index_col="rid", float_precision="round_trip")
    neighbors, _, files = sample_file("india_extra", directory=ARCHIVE / "neighborhood", locations=labels)
    assert len(labels) == 50_000 and labels.index.equals(features.index) and labels.index.equals(neighbors.index)
    assert not labels.duplicated(["lon", "lat"]).any()
    prior_lock = ARCHIVE / "results/india_lock_200000.json"
    receipt = json.loads(prior_lock.read_text())
    for path in [loc, predictors, *files]:
        assert digest(path) == receipt["inputs"][path.relative_to(WORK).as_posix()]
    excluded = pd.read_csv(WET_REVIEW, usecols=["source_row", "source_col"])
    removed = set(excluded.itertuples(index=False, name=None))
    reviewed = pd.read_csv(PAIRS, float_precision="round_trip")
    reviewed_coords = set(zip(reviewed.lon.round(8), reviewed.lat.round(8), strict=True))
    assert len(reviewed) == 48 and reviewed.pair_id.nunique() == 24
    assert reviewed.groupby("pair_id").flooded.sum().eq(1).all()
    source_files = [loc, predictors, *files, prior_lock, PAIRS, WET_REVIEW]
    radar = []
    for event, group in labels.groupby("event", sort=True):
        grids = list(WORK.glob(f"*/source/{event}.npz"))
        assert len(grids) == 1, (event, grids)
        grid_path = grids[0]
        meta_path = grid_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text())
        if meta["dataset"] != "COPERNICUS/S1_GRD":
            continue
        source_files.extend([grid_path, meta_path])
        row, col = group.source_row, group.source_col
        dx, _, west, _, dy, north = meta["transform"]
        np.testing.assert_allclose(west + (col + .5)*dx, group.lon, atol=3e-12, rtol=0)
        np.testing.assert_allclose(north + (row + .5)*dy, group.lat, atol=3e-12, rtol=0)
        with np.load(grid_path) as grid:
            assert (grid["in_india"][row, col] == 1).all()
            assert (grid["main_basin"][row, col] == group.hydrobasins_main_basin).all()
            valid = grid["valid_fraction"][row, col]
            wet = grid["new_water_fraction"][row, col]
            dry = grid["dry_fraction"][row, col]
        assert (valid >= .8).all()
        assert (wet[group.flooded.eq(1)] >= .5).all() and (dry[group.flooded.eq(0)] >= .8).all()
        part = group.join(features[BASE[:-2]]).join(neighbors).assign(
            date=meta["radar_day"], primary_clear_fraction=valid,
            primary_new_water_fraction=wet, primary_dry_fraction=dry,
            verification="archived Sentinel-1 change detection")
        near_reviewed = [(round(lon, 8), round(lat, 8)) in reviewed_coords
                         for lon, lat in zip(part.lon, part.lat, strict=True)]
        part = part.loc[~np.asarray(near_reviewed)]
        if event == "wainganga_2022":
            earlier = [(r, c) in removed for r, c in zip(part.source_row, part.source_col, strict=True)]
            part = part.loc[~np.asarray(earlier)]
        radar.append(part)
    reserve = pd.concat(radar).sort_index()
    assert np.isfinite(reserve[BASE].to_numpy()).all()
    return reserve, reviewed, source_files


def terrain_flood(reserve):
    wet = reserve.flooded.eq(1)
    for column, (low, high) in SCREEN.items():
        wet &= reserve[column].between(low, high)
    return reserve.loc[wet].copy()


def historic_screen():
    import ee
    from review_krishna import cell_means

    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    reserve, _, _ = source_data()
    candidates = terrain_flood(reserve)
    print(f"Checking historical seasonal water at {len(candidates):,} candidate flood cells", flush=True)

    def get_history(key, points):
        year, month = key
        history = ee.ImageCollection("JRC/GSW1_4/MonthlyHistory").filter(ee.Filter.eq("month", month))
        history = history.filterDate("1984-01-01", f"{min(year, 2022)}-01-01").select("water")
        sums = history.map(lambda im: im.eq(2).rename("wet").addBands(im.gt(0).rename("seen"))).sum()
        coverage = sums.select("seen").gte(5).rename("history_observed_area")
        recurring = coverage.And(sums.select("wet").divide(sums.select("seen").max(1)).gte(.2))
        permanent = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(80)
        names = ["history_observed_area", "jrc_recurring_or_permanent_area"]
        evidence = coverage.addBands(recurring.Or(permanent)).rename(names).unmask(0, sameFootprint=False)
        # Sentinel-1 label grids use nominal 100 m cells.
        step = .0008983152841195216
        return cell_means(points, evidence, names, [step, 0, 0, 0, -step, 0])

    date = pd.to_datetime(candidates.date)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(get_history, key, part.iloc[i:i+350])
                 for key, part in candidates.groupby([date.dt.year, date.dt.month], sort=True)
                 for i in range(0, len(part), 350)]
        water = pd.concat([job.result() for job in tasks]).sort_index()
    assert water.index.equals(candidates.index) and water.ge(0).all().all() and water.le(1).all().all()
    where = RESULTS / "historical_water.csv"
    save_csv(water.rename_axis("rid").reset_index(), where)
    print(f"{int(water.jrc_recurring_or_permanent_area.gt(.10).sum()):,} wet cells excluded by water history", flush=True)


def xy(points):
    # EPSG:7755 gives distances in metres.
    transform = Transformer.from_crs(4326, 7755, always_xy=True)
    easting, northing = transform.transform(points.lon.to_numpy(), points.lat.to_numpy())
    return np.column_stack([easting, northing])


def form_event_pairs(flood, dry):
    if flood.empty or dry.empty:
        return pd.DataFrame()
    distance = cdist(xy(flood), xy(dry))
    allowed = (distance >= 200) & (distance <= MAX_PAIR_DISTANCE)
    cost = distance / MAX_PAIR_DISTANCE
    for feature, limit in TERRAIN_LIMITS.items():
        difference = np.abs(flood[feature].to_numpy()[:, None] - dry[feature].to_numpy())
        allowed &= difference <= limit
        cost += difference / limit
    # Rank candidate flood points by similarity to Nam Ngum.
    hard = flood.slope.ge(4) & flood.hand.ge(5)
    score = ((flood.elevation - 218).abs() / 100 + (flood.slope - 4).abs() / 8
             + (np.log1p(flood.hand) - np.log1p(2.6)).abs() / 2
             + (np.log1p(flood.distance_to_river) - np.log1p(382)).abs() / 3)
    cost += (.05 * score - .30 * hard).to_numpy()[:, None]
    unmatched = np.full((len(flood), len(flood)), 1000.)
    fi, di = linear_sum_assignment(np.hstack([np.where(allowed, cost, np.inf), unmatched]))
    matched = di < len(dry)
    fi, di = fi[matched], di[matched]
    return pd.DataFrame(dict(wet_rid=flood.index[fi], dry_rid=dry.index[di], distance_m=distance[fi, di],
                             priority=score.iloc[fi].to_numpy() - 2 * hard.iloc[fi].to_numpy(),
                             event=flood.event.iloc[0])).sort_values(["priority", "distance_m", "wet_rid"])


def assemble(reserve, reviewed, sources):
    history_path = RESULTS / "historical_water.csv"
    history = pd.read_csv(history_path, index_col="rid", float_precision="round_trip")
    candidates = terrain_flood(reserve)
    assert candidates.index.equals(history.index)
    flood = candidates.join(history)
    flood = flood.loc[flood.jrc_recurring_or_permanent_area.le(.10)]
    dry = reserve.loc[reserve.flooded.eq(0)]
    by_event = {event: form_event_pairs(wet, dry.loc[dry.event.eq(event)])
                for event, wet in flood.groupby("event", sort=True)}
    capacity = {event: len(table) for event, table in by_event.items()}
    print("Eligible radar pairs after history and matching checks:", capacity, flush=True)
    required = TARGET_PAIRS - reviewed.pair_id.nunique()
    if sum(capacity.values()) < required:
        raise ValueError(f"Need {required} archive pairs. Matched {sum(capacity.values())} with the fixed rules.")
    # Share the sample budget across reaches.
    selected = []
    remaining = required
    for j, event in enumerate(sorted(capacity, key=lambda name: (capacity[name], name))):
        count = min(capacity[event], remaining // (len(capacity) - j))
        selected.append(by_event[event].iloc[:count])
        remaining -= count
    matched = pd.concat(selected, ignore_index=True)
    assert remaining == 0 and len(matched) == required
    matched.index += 25
    wet_rows = flood.loc[matched.wet_rid].assign(pair_id=matched.index, pair_distance_m=matched.distance_m.to_numpy())
    dry_rows = dry.loc[matched.dry_rid].assign(pair_id=matched.index, pair_distance_m=matched.distance_m.to_numpy())
    reviewed = reviewed.assign(region="Wainganga reach", verification="two radar acquisitions plus July water history",
                               hydrobasins_main_basin=4050027780,
                               jrc_recurring_or_permanent_area=reviewed.any_recurring_water)
    columns = ["pair_id", "pair_distance_m", "event", "region", "date", "lon", "lat", "flooded",
               "source_row", "source_col", "verification", "hydrobasins_main_basin",
               "primary_clear_fraction", "primary_new_water_fraction", "primary_dry_fraction",
               "jrc_recurring_or_permanent_area", "history_observed_area", *BASE]
    extra = (pd.concat([reviewed, wet_rows, dry_rows], ignore_index=True)[columns]
             .sort_values(["pair_id", "flooded"], ascending=[True, False]).reset_index(drop=True))
    assert len(extra) == 2*TARGET_PAIRS and extra.pair_id.nunique() == TARGET_PAIRS
    assert extra.groupby("pair_id").flooded.agg(lambda labels: sorted(labels) == [0, 1]).all()
    assert not extra.duplicated(["lon", "lat"]).any()
    assert extra.groupby("pair_id").event.nunique().eq(1).all()
    assert np.isfinite(extra[BASE].to_numpy()).all()
    supplement_path = RESULTS / "added_india_samples.csv.gz"
    save_csv(extra, supplement_path)
    wet = extra.loc[extra.flooded.eq(1)].copy()
    wet["steeper_raised"] = wet.slope.ge(4) & wet.hand.ge(5)
    event_summary = wet.groupby(["event", "region", "date"], as_index=False).agg(
        pairs=("pair_id", "size"), steeper_raised=("steeper_raised", "sum"),
        median_elevation_m=("elevation", "median"), median_slope_deg=("slope", "median"),
        median_HAND_m=("hand", "median"), median_NDVI=("ndvi", "median"))
    plan = RESULTS / "addition_by_event.csv"
    save_csv(event_summary.sort_values("pairs", ascending=False), plan)
    print(event_summary.to_string(index=False), flush=True)
    return extra, [*sources, history_path, supplement_path, plan]


def fit():
    assert sklearn.__version__ == "1.8.0"
    original_path = ORIGINAL / "india_model_lock.json"
    original = json.loads(original_path.read_text())
    baseline = original["models"]["add"]
    assert digest(WORK / baseline["model_path"]) == baseline["model_sha256"]
    reserve, reviewed, sources = source_data()
    extra, sources = assemble(reserve, reviewed, sources)
    x, labels, baseline_files, _, _ = load_150k(write_roster=False)
    rivers, coordinates, files = sample_file("india")
    baseline_files.extend(files)
    assert all(digest(path) == original["inputs"][path.relative_to(WORK).as_posix()] for path in baseline_files)
    assert len(x) == len(labels) == 150_000 and x.index.equals(labels.index) and x.index.equals(rivers.index)
    np.testing.assert_allclose(coordinates, labels[["lon", "lat"]], rtol=0, atol=1e-12)
    coordinates_seen = set(zip(labels.lon.round(8), labels.lat.round(8), strict=True))
    assert not any(pair in coordinates_seen for pair in zip(extra.lon.round(8), extra.lat.round(8), strict=True))
    original_regions = labels.groupby("event").region.first()
    assert extra.event.map(original_regions).eq(extra.region).all()
    x = pd.concat([x.join(rivers)[BASE], extra[BASE]], ignore_index=True)
    labels = pd.concat([labels, extra.assign(is_original=False)[labels.columns]], ignore_index=True)
    y = labels.flooded.to_numpy()
    assert len(x) == len(y) == 155_000 and y.sum() == 77_500
    design = dict(unmodified_base_rows=150_000, added_rows=5000, removed_rows=0, pairs=TARGET_PAIRS,
                  radar_reviewed_wainganga_pairs=24, flood_profile_bounds=SCREEN,
                  max_archive_pair_distance_m=MAX_PAIR_DISTANCE, archive_pair_tolerances=TERRAIN_LIMITS,
                  qualification="Indian Sentinel-1 event maps, with an archive Landsat water recurrence screen. The 24 reviewed Wainganga pairs also have two radar acquisitions.",
                  candidate_scope="19 archived supplementation events screened. Selection uses the previously described Nam Ngum terrain profile, with no foreign labels in fitting or cutoff selection.")
    lock = lock_india(x, labels, y, [*sources, *baseline_files, original_path], original,
                     artifact_dir=RESULTS, name=MODEL, design=design)
    forest = estimator(15, leaf=1, columns=BASE).fit(x, y)
    compare(forest, lock, artifact_dir=RESULTS, model_name=MODEL,
            output=WORK.parent / "outputs/india_155k_A_terrain_4_sites.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("history", "fit"))
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "history":
        historic_screen()
    else:
        fit()
