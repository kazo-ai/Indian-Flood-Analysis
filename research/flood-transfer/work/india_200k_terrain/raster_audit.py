"""Count distinct archived flood candidates and same-event dry capacity locally."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from audit import GAP_M, PAIR_M, original_locations, xy
from design import PROFILES, TARGET_PAIRS
from public_raster import OUT, event_grids

HERE = Path(__file__).resolve().parent


def read_labels(path):
    with np.load(path) as bands:
        inside = bands["in_india"] == 1
        if "valid_fraction" in bands:
            valid = inside & (bands["valid_fraction"] >= .8)
            wet = valid & (bands["new_water_fraction"] >= .5)
            dry = valid & (bands["dry_fraction"] >= .8) & (bands["new_water_fraction"] <= .05)
        else:
            valid = (inside & (bands["clear_views"] >= 2) & (bands["clear_perc"] >= .20)
                     & (bands["permanent_fraction"] >= 0) & (bands["permanent_fraction"] <= .10))
            wet = valid & (bands["flooded"] == 1)
            dry = valid & (bands["flooded"] == 0)
    return wet, dry


def locations(mask, transform):
    dx, _, x0, _, dy, y0 = transform
    row, col = np.nonzero(mask)
    return pd.DataFrame(dict(lon=x0 + (col + .5) * dx, lat=y0 + (row + .5) * dy))


def count_event(event, mask_path, source, meta, original, seen):
    with np.load(mask_path) as part:
        terrain = part["mask"]
    wet, dry = read_labels(source)
    assert terrain.shape == wet.shape, (event, terrain.shape, wet.shape)
    transform = meta["transform"]
    metres = abs(transform[0]) * 111195
    distance = distance_transform_edt(~wet) * metres
    dry &= (distance >= 300) & (distance <= PAIR_M)
    result = []
    for idx, profile in enumerate(PROFILES):
        similar = (terrain & (1 << idx)) != 0
        wet_xy = xy(locations(wet & similar, transform))
        dry_xy = xy(locations(dry & similar, transform))
        wet_xy = wet_xy[original.query(wet_xy)[0] >= GAP_M]
        dry_xy = dry_xy[original.query(dry_xy)[0] >= GAP_M]
        near = (cKDTree(dry_xy).query(wet_xy, distance_upper_bound=PAIR_M)[0] < PAIR_M
                if len(dry_xy) else np.zeros(len(wet_xy), dtype=bool))
        upper_bound = min(int(near.sum()), len(dry_xy))
        new_wet = {tuple(a) for a in wet_xy[near].round(2)} - seen[profile]
        seen[profile].update(new_wet)
        result.append(dict(event=event, profile=profile, dataset=meta["dataset"],
                           radar_day=meta.get("radar_day", ""), event_id=meta.get("id"),
                           wet_rows=len(wet_xy), dry_rows=len(dry_xy),
                           wet_with_nearby_dry=int(near.sum()), uncounted_wet_with_nearby_dry=len(new_wet),
                           pair_upper_bound=upper_bound))
    return result


def audit():
    original = cKDTree(xy(original_locations()))
    rows, unavailable = [], []
    seen = {p: set() for p in PROFILES}
    indexes = list(event_grids())
    for event, source, meta in indexes:
        mask = OUT / f"{event}.npz"
        if not mask.exists():
            unavailable.append(event)
            continue
        rows.extend(count_event(event, mask, source, meta, original, seen))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "raster_event_capacity.csv", index=False)
    print(f"Screened {len(indexes) - len(unavailable)}/{len(indexes)} archived grids")
    if not table.empty:
        print(table.groupby("profile")[["wet_rows", "dry_rows", "wet_with_nearby_dry", "uncounted_wet_with_nearby_dry",
                                        "pair_upper_bound"]].sum().to_string())
        print(table.groupby(["profile", "dataset"]).wet_rows.sum().to_string())
    summary = dict(complete_events=len(indexes) - len(unavailable), missing_terrain=unavailable,
                   required_pairs=TARGET_PAIRS, note="Candidates before water-history and one-to-one terrain matching")
    (HERE / "raster_audit_status.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    audit()
