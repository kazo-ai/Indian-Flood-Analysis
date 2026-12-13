"""Select verified label cells from new Indian drainages."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from sklearn.neighbors import BallTree

from download_grids import PREVIOUS, REACHES, SOURCE

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = HERE / "samples"
SAMPLES_PER_CLASS = 2400
MIN_ELIGIBLE = 300
MIN_DISTANCE_KM = 50
sys.path.insert(0, str(PREVIOUS))
from prepare_points import gfd_masks


def locs(lon, lat):
    return np.deg2rad(np.column_stack((lat, lon)))


def sample_candidates(event, previous, reaches=REACHES, source=SOURCE, *, tributary=False):
    _, region, _, (seed_lon, seed_lat) = reaches[event]
    meta = json.loads((source / f"{event}.json").read_text())
    with np.load(source / f"{event}.npz") as array:
        data = {name: array[name] for name in array.files}
    dx, _, x0, _, dy, y0 = meta["transform"]
    seed_col = int(np.floor((seed_lon - x0) / dx))
    seed_row = int(np.floor((seed_lat - y0) / dy))
    assert data["in_india"][seed_row, seed_col] == 1
    main_basin = int(data["main_basin"][seed_row, seed_col])
    assert main_basin > 0
    geography = (data["in_india"] == 1) & (data["main_basin"] == main_basin)
    if tributary:
        subbasin = int(data["subbasin"][seed_row, seed_col])
        assert subbasin > 0
        geography &= data["subbasin"] == subbasin
    flood, dry = gfd_masks(data, geography)
    distances = distance_transform_edt(~flood)
    dry &= (distances >= 2) & (distances <= 16)

    indices = {}
    for y, mask in ((1, flood), (0, dry)):
        row, col = np.nonzero(mask)
        xy = locs(x0 + (col + .5) * dx, y0 + (row + .5) * dy)
        if len(xy):
            eligible = previous.query(xy, k=1, return_distance=True)[0].ravel() * 6371.0088 >= MIN_DISTANCE_KM
            row, col = row[eligible], col[eligible]
        indices[y] = np.column_stack((row, col))
    available = min(len(indices[0]), len(indices[1]))
    dates = [datetime.fromtimestamp(meta[key] / 1000, timezone.utc).date().isoformat()
             for key in ("system:time_start", "system:time_end")]
    report = dict(event=event, region=region, hydrobasins_main_basin=main_basin, dfo_id=int(meta["id"]),
                  catalog_dates=" to ".join(dates), eligible_flood=len(indices[1]), eligible_dry=len(indices[0]),
                  seed_lon=seed_lon, seed_lat=seed_lat)
    if tributary:
        report["hydrobasins_subbasin"] = subbasin
    print(report, flush=True)
    return report, meta, indices, available


def prepare_reaches(reaches, source, samples, prior_rosters, prior_basin_ids, *, tributary_candidates=(),
                    sample_cap=SAMPLES_PER_CLASS, selection_filename="candidate_selection.csv"):
    old = pd.concat([pd.read_csv(file, usecols=["lon", "lat"]) for file in prior_rosters], ignore_index=True)
    tree = BallTree(locs(old.lon, old.lat), metric="haversine")
    existing = set(prior_basin_ids)
    selected_tributaries = set()
    samples.mkdir(exist_ok=True)
    rows = []
    for event in reaches:
        report, meta, indices, count = sample_candidates(
            event, tree, reaches, source, tributary=event in tributary_candidates)
        basin = report["hydrobasins_main_basin"]
        tributary = report.get("hydrobasins_subbasin")
        if (tributary is None and basin in existing) or tributary in selected_tributaries:
            report["selection"] = "basin already represented"
        elif count < MIN_ELIGIBLE:
            report["selection"] = "fewer than 300 eligible cells of one class"
        else:
            report["selection"] = "selected"
            if tributary is None:
                existing.add(basin)
            else:
                selected_tributaries.add(tributary)
            count = min(sample_cap, count)
            rng = np.random.default_rng(42)
            selected = [points[rng.choice(len(points), size=count, replace=False)]
                        for _, points in sorted(indices.items())]
            row, col = np.concatenate(selected).T
            dx, _, x0, _, dy, y0 = meta["transform"]
            table = pd.DataFrame(dict(lon=x0 + (col + .5) * dx, lat=y0 + (row + .5) * dy,
                                      flooded=np.repeat([0, 1], count), event=event, region=report["region"],
                                      hydrobasins_main_basin=basin, source_row=row, source_col=col))
            table = table.sort_values(["source_row", "source_col"]).reset_index(drop=True)
            assert not table.duplicated(["source_row", "source_col"]).any()
            table.index.name = "rid"
            table.to_csv(samples / f"{event}_labels.csv")
            meta.update(report, sampled_flood=count, sampled_dry=count, nominal_scale_m=250,
                        filter_rule="Clear views >=2, clear fraction >=0.20, permanent water fraction <=0.10. "
                                    "Dry controls 2–16 pixels from mapped flood. Both labels at least 50 km "
                                    "from the preceding training footprint.")
            (samples / f"{event}_labels.json").write_text(json.dumps(meta, indent=2) + "\n")
        rows.append(report)
    pd.DataFrame(rows).to_csv(samples / selection_filename, index=False)


def main():
    prior_rosters = [WORK / "repo/data/processed/flood_dataset.csv",
                     PREVIOUS / "results/new_basin_training_roster.csv"]
    previous_basins = pd.read_csv(PREVIOUS / "results/new_basin_samples.csv").hydrobasins_main_basin
    prepare_reaches(REACHES, SOURCE, SAMPLES, prior_rosters, previous_basins)


if __name__ == "__main__":
    main()
