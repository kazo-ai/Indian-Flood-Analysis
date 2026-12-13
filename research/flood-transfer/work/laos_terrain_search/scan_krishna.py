"""Screen additional Indian flood pixels without fitting or changing any model."""
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
from pathlib import Path
import sys

import ee
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "locked_transfer"))
from extract_common import ALL, extra_predictors, point_values, predictors

sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_rivers import COLUMNS as RIVER_COLUMNS, build_layers


def main(event="krishna_2009"):
    configs = {
        "krishna_2009": ("more_india_events", 4050027940, 9182, 2),
        "wainganga_2022": ("india_events_round4", 4050027780, 15735, 4),
    }
    collection, basin, expected, roster_count = configs[event]
    tag = event.split("_")[0]
    source = WORK / collection / "source" / event
    meta = json.loads(source.with_suffix(".json").read_text())
    grid = np.load(source.with_suffix(".npz"))
    geography = (grid["in_india"] == 1) & (grid["main_basin"] == basin)
    if event == "krishna_2009":
        keep = (geography & (grid["clear_views"] >= 2) & (grid["clear_perc"] >= 0.20)
                & (grid["permanent_fraction"] >= 0) & (grid["permanent_fraction"] <= 0.10)
                & (grid["flooded"] == 1))
    else:
        keep = geography & (grid["valid_fraction"] >= .80) & (grid["new_water_fraction"] >= .50)
    row, col = np.nonzero(keep)
    dx, _, west, _, dy, north = meta["transform"]
    points = pd.DataFrame({"source_row": row, "source_col": col,
                           "lon": west + (col + .5) * dx, "lat": north + (row + .5) * dy})
    prior_rosters = (
        WORK / "repo/data/processed/flood_dataset.csv",
        WORK / "india_basin_expansion/results/new_basin_training_roster.csv",
        WORK / "more_india_events/results/new_india_training_roster.csv",
        WORK / "india_events_round3/results/new_india_training_roster.csv")
    old = pd.concat([pd.read_csv(p, usecols=["lon", "lat"]) for p in prior_rosters[:roster_count]])
    tree = BallTree(np.deg2rad(old[["lat", "lon"]]), metric="haversine")
    distance = tree.query(np.deg2rad(points[["lat", "lon"]]), k=1)[0].ravel() * 6371.0088
    points = points.loc[distance >= 50].reset_index(drop=True)
    points.index.name = "rid"
    assert len(points) == expected, (len(points), expected)
    directory = WORK / collection / "samples"
    labels = pd.read_csv(directory / f"{event}_labels.csv", index_col="rid")
    features = pd.read_csv(directory / f"{event}.csv", index_col="rid")
    columns = ["elevation", "slope", "hand", "soil_texture"]
    cached = labels[["source_row", "source_col"]].join(features[columns])
    combined = points.reset_index().merge(cached, on=["source_row", "source_col"], how="left",
                                         validate="one_to_one").set_index("rid")
    missing = combined.loc[combined.elevation.isna(), ["lon", "lat"]]
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    base, projection = predictors()
    hand = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").rename("hand")
    image = base.addBands(hand).select(columns)
    cache = HERE / "terrain_cache"
    cache.mkdir(exist_ok=True)

    def fetch(start):
        group = missing.iloc[start:start + 1200]
        path = cache / f"{tag}_{start:05}.csv"
        if path.exists():
            values = pd.read_csv(path, index_col="rid")
        else:
            values = point_values(image, projection, columns, group)
            values.to_csv(path)
        assert set(values.index) == set(group.index)
        print(f"Screened {len(values)} additional mapped flood pixels", flush=True)
        return values

    with ThreadPoolExecutor(max_workers=2) as pool:
        for values in pool.map(fetch, range(0, len(missing), 1200)):
            combined.loc[values.index, columns] = values[columns]
    assert combined[["elevation", "slope", "hand"]].notna().all().all()
    used = pd.read_csv(WORK / collection / "results/new_india_training_roster.csv")
    used = used.loc[used.event.eq(event) & used.flooded.eq(1)]
    used_cells = set(zip(used.source_row, used.source_col))
    combined["in_original_A"] = [(r, c) in used_cells
                                  for r, c in zip(combined.source_row, combined.source_col)]
    combined["terrain_screen"] = (combined.elevation.between(150, 800)
                                   & combined.slope.between(4, 20) & combined.hand.between(5, 50))
    combined["soil_available"] = combined.soil_texture.notna()
    candidates = combined.loc[combined.terrain_screen & combined.soil_available & ~combined.in_original_A]
    combined.to_csv(HERE / f"{tag}_all_flood_terrain.csv")
    candidates.to_csv(HERE / f"{tag}_additional_terrain_candidates.csv")
    feature_path = HERE / f"{tag}_candidate_predictors.csv"
    common = point_values(base.addBands(extra_predictors()).select(ALL), projection, ALL, candidates)
    river_image, river_grid = build_layers()
    rivers = point_values(river_image, river_grid, RIVER_COLUMNS, candidates)
    predictors_table = common.join(rivers).reindex(candidates.index)
    np.testing.assert_allclose(predictors_table[columns], candidates[columns], rtol=1e-6, atol=1e-6)
    predictors_table["aspect_east"] = np.sin(np.deg2rad(predictors_table.aspect))
    predictors_table["aspect_north"] = np.cos(np.deg2rad(predictors_table.aspect))
    model_columns = json.loads((WORK / "river_predictor_trial/results/india_model_lock.json").read_text())["models"]["add"]["columns"]
    predictors_table[model_columns].to_csv(feature_path)
    complete = predictors_table[model_columns].notna().all(axis=1)
    report = dict(event=event, dataset=meta["dataset"], date=meta.get("radar_day", "2009-09-25 to 2009-10-12"),
                  mapped_flood_pixels=len(combined), in_original_A=int(combined.in_original_A.sum()),
                  terrain_screen_pixels=int(combined.terrain_screen.sum()),
                  terrain_screen_with_soil=int((combined.terrain_screen & combined.soil_available).sum()),
                  unused_terrain_candidates=len(candidates),
                  complete_A_predictor_candidates=int(complete.sum()),
                  missing_A_predictors=predictors_table[model_columns].isna().sum().to_dict(),
                  candidate_predictors_sha256=hashlib.sha256(feature_path.read_bytes()).hexdigest(),
                  source_grid_sha256=hashlib.sha256(source.with_suffix(".npz").read_bytes()).hexdigest(),
                  candidate_medians=candidates[columns].median().to_dict(),
                  candidate_ndvi_median=float(predictors_table.ndvi.median()),
                  candidate_land_cover_counts=predictors_table.land_cover.value_counts().to_dict(),
                  screen="Elevation 150-800 m, slope 4-20 degrees, HAND 5-50 m, inclusive.",
                  status="Satellite-derived candidates. All A predictors checked. Independent label review and matched dry controls still needed. No model fitted.",
                  evaluation_note="Screen informed by previously inspected Laos errors; subsequent Laos evaluation is exploratory.")
    (HERE / f"{tag}_scan_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "krishna_2009")
