"""Verify new Indian training pairs before making either 200k training cohort."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from audit import GAP_M, PAIR_M, original_locations, terrain_mask, xy
from design import PROFILES, TARGET_PAIRS, TERRAIN
from public_raster import event_grids
from raster_audit import read_labels
from public_features import COLUMN_ORDER, NODATA

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "india_def_150k"))
from run_def import FEATURES
from permanent_water import EARTH_M, LIMIT_M, unit_vectors
from benchmark_locked import add_aspect
from stream_order import nearest, river_subset

PHYSICAL_SCALES = np.array([60, 5, 12, 1000, 45, .15])
# Use two Nam Ngum profiles for valley floods and greener, raised misses.
CENTERS = {"Laos": [[218, 4, 2.6, 382, 18.5, .623], [248, 8, 15.8, 1003, 75, .769]],
           "Yeoju": [[45, 3, 2, 278, 21, .337]]}
PAIR_ROSTER = HERE / "terrain_supplement.csv.gz"


def rows_for(event, raster, source, meta, original):
    wet, dry = read_labels(source)
    dx, _, x0, _, dy, y0 = meta["transform"]
    distance = distance_transform_edt(~wet) * abs(dx) * 111195
    dry &= (distance >= 300) & (distance <= PAIR_M)
    with np.load(raster) as layers, np.load(source) as evidence:
        history = (layers["same_month_water"] >= 0) & (layers["same_month_water"] <= .10)
        history &= layers["history_coverage"] >= .50
        ny, nx = wet.shape
        include = (wet | dry) & history
        for name in COLUMN_ORDER[:-2]:
            include &= layers[name] != NODATA
        for name in set(TERRAIN):
            ranges = np.zeros((ny, nx), dtype=bool)
            data = layers[name]
            for limits in PROFILES.values():
                low, high = limits[name]
                ranges |= (data >= low) & (data <= high)
            include &= ranges
        r, c = np.nonzero(include)
        data = pd.DataFrame({name: layers[name][r, c] for name in COLUMN_ORDER})
        data = data.assign(event=event, lon=x0 + (c + .5) * dx, lat=y0 + (r + .5) * dy, flooded=wet[r, c].astype(int),
                           source_row=r, source_col=c, main_basin=evidence["main_basin"][r, c].astype(np.int64),
                           dataset=meta["dataset"], event_date=meta.get("radar_day", ""))
    distance, _ = original.query(xy(data))
    return data.loc[distance >= GAP_M].reset_index(drop=True)


def match_within_basin(wet, dry, profile):
    if wet.empty or dry.empty:
        return []
    w_xy, d_xy = xy(wet), xy(dry)
    w_values, d_values = wet[list(TERRAIN)].to_numpy(), dry[list(TERRAIN)].to_numpy()
    w_features = np.column_stack([w_xy / 4000, w_values / PHYSICAL_SCALES])
    d_features = np.column_stack([d_xy / 4000, d_values / PHYSICAL_SCALES])
    _, near = cKDTree(d_features).query(w_features, k=list(range(1, min(48, len(dry)) + 1)))
    values = np.asarray(CENTERS[profile]) / PHYSICAL_SCALES
    similarity = cKDTree(values).query(w_values / PHYSICAL_SCALES)[0]
    selected, used = [], set()
    wet_ids, dry_ids = wet.index.to_numpy(), dry.index.to_numpy()
    for i in np.argsort(similarity, kind="stable"):
        for j in near[i]:
            if j in used:
                continue
            gap = np.linalg.norm(w_xy[i] - d_xy[j])
            terrain_gap = np.abs(w_values[i] - d_values[j])
            if 200 <= gap <= PAIR_M and np.all(terrain_gap <= PHYSICAL_SCALES):
                used.add(j)
                selected.append((int(wet_ids[i]), int(dry_ids[j]), float(similarity[i]), float(gap)))
                break
    return selected


def extract_pairs(data, profile):
    possible = data.loc[terrain_mask(data, profile)]
    pair = []
    for _, table in possible.groupby("main_basin"):
        pair.extend(match_within_basin(table.loc[table.flooded.eq(1)], table.loc[table.flooded.eq(0)], profile))
    return sorted(pair, key=lambda x: x[2])


def stable_water_distance(points, file):
    with np.load(file) as raster:
        row, col = np.nonzero(raster["mask"])
        dx, _, x0, _, dy, y0 = raster["transform"]
    if not len(row):
        return np.full(len(points), LIMIT_M)
    shore = unit_vectors(x0 + (col + .5) * dx, y0 + (row + .5) * dy)
    coords = unit_vectors(points.lon.to_numpy(), points.lat.to_numpy())
    separation, _ = cKDTree(shore).query(coords)
    distance = 2 * EARTH_M * np.arcsin(separation / 2)
    return np.minimum(distance, LIMIT_M)


def select(pools, records, profile):
    seen = set()
    selected, progress = [], defaultdict(int)
    events = sorted(pools)
    limit = TARGET_PAIRS[profile]
    # Allocate pairs round-robin across events.
    while len(selected) < limit:
        count = len(selected)
        for event in events:
            pairs = pools[event][profile]
            rows = records[event]
            while progress[event] < len(pairs):
                wet, dry, score, distance = pairs[progress[event]]
                progress[event] += 1
                coords = tuple(map(tuple, rows.loc[[wet, dry], ["lon", "lat"]].round(7).to_numpy()))
                if not seen.intersection(coords):
                    seen.update(coords)
                    selected.append((event, wet, dry, score, distance))
                    break
            if len(selected) == limit:
                break
        if len(selected) == count:
            break
    result = []
    by_event = defaultdict(list)
    for index, (event, wet, dry, score, distance) in enumerate(selected):
        by_event[event].append((index, wet, dry, score, distance))
    for event, entries in by_event.items():
        index, wet, dry, score, distance = zip(*entries, strict=True)
        ids = np.column_stack((wet, dry)).ravel()
        cells = records[event].loc[ids].copy()
        cells = cells.assign(profile=profile, pair=np.repeat(index, 2), terrain_distance=np.repeat(score, 2),
                             pair_distance_m=np.repeat(distance, 2))
        result.append(cells)
    return result, len(selected)


def assemble(tiles):
    original = cKDTree(xy(original_locations()))
    pools, records, summary = {}, {}, []
    for event, source, meta in event_grids():
        raster = tiles / f"{event}.npz"
        if not raster.exists() or not (tiles / f"{event}_water.npz").exists():
            continue
        data = rows_for(event, raster, source, meta, original)
        records[event] = data
        pools[event] = {key: extract_pairs(data, key) for key in PROFILES}
        print(event, len(data), {key: len(value) for key, value in pools[event].items()}, flush=True)
        summary.extend(dict(event=event, profile=key, verified_pairs=len(value)) for key, value in pools[event].items())
    pd.DataFrame(summary).to_csv(HERE / "verified_event_pairs.csv", index=False)
    counts, parts = {}, []
    for profile in PROFILES:
        rows, count = select(pools, records, profile)
        counts[profile] = count
        parts.extend(rows)
    (HERE / "verified_pair_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(f"{counts} unique matched pairs, required {TARGET_PAIRS}", flush=True)
    if counts != TARGET_PAIRS:
        return
    all_pairs = pd.concat(parts, ignore_index=True)
    assert len(all_pairs) == 50_000 and not all_pairs[["lon", "lat"]].round(7).duplicated().any()
    for event, rows in all_pairs.groupby("event"):
        all_pairs.loc[rows.index, "permanent_water_distance_m"] = stable_water_distance(rows, tiles / f"{event}_water.npz")
    archive = WORK / "india_abc_150k/source/rivers_as.zip"
    points = all_pairs[["lon", "lat"]]
    with TemporaryDirectory(prefix="flood-streams-") as tmp, ZipFile(archive) as z:
        for name in z.namelist():
            if Path(name).suffix.lower() in {".dbf", ".shx", ".prj", ".shp", ".sbn", ".sbx"}:
                z.extract(name, tmp)
        layer, = Path(tmp).rglob("*.shp")
        lines = river_subset(points, layer)
        all_pairs["stream_order"] = nearest(points, lines).stream_order
    all_pairs["drainage_density_2km"] = all_pairs["drainage_density_2km"].astype(float) * 1465
    add_aspect(all_pairs)
    assert np.isfinite(all_pairs[list(set(FEATURES["baseline"]) | set(FEATURES["E"]))].to_numpy()).all()
    draft = PAIR_ROSTER.with_suffix(".tmp")
    all_pairs.to_csv(draft, index=False, compression="gzip")
    draft.replace(PAIR_ROSTER)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tiles", type=Path)
    assemble(cli.parse_args().tiles)
