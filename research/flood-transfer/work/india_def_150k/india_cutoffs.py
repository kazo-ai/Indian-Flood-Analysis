"""Lock Extra Trees cutoffs after adding Indian city and river-basin validation folds."""
import argparse
import json
import os
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

from no_annual_rain import SITES, verify_metrics
from run_def import BASE, PRIOR, WORK, digest, metrics, sample_file
from run_trial import CUTOFFS, estimator, load_150k
from sample_rivers import ROSTERS
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/india_cutoffs"
OUT = WORK.parent / "outputs/india_150k_expanded_cutoffs_10_sites.csv"
REFERENCE = ROOT / "results/water_and_drainage"
REFERENCE_SCORES = WORK.parent / "outputs/india_150k_A_water_and_drainage_10_sites.csv"
BOUNDARIES = RESULTS / "hydrobasins_level5.geojson"
ASSET = "WWF/HydroSHEDS/v1/Basins/hybas_5"
URBAN = {"Chennai": (4050028210, "chennai_2015"), "Vijayawada": (4050027940, "budameru_2024")}
RIVERS = {"Cauvery": 4050028770, "Godavari": 4050027780, "Mahanadi": 4050027100}
BUFFER_KM = 50
EARTH_RADIUS_KM = 6371.0088
BASELINE = "original"
CRITERIA = {"expanded_F1": "mean_f1", "expanded_balanced_accuracy": "mean_balanced_accuracy"}


def fetch_boundaries():
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    basins = [item[0] for item in URBAN.values()] + list(RIVERS.values())
    result = ee.FeatureCollection(ASSET).filter(ee.Filter.inList("MAIN_BAS", basins)).select(["MAIN_BAS"]).getInfo()
    assert {feature["properties"]["MAIN_BAS"] for feature in result["features"]} == set(basins)
    temporary = BOUNDARIES.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, separators=(",", ":")))
    temporary.replace(BOUNDARIES)
    print(f"Downloaded {len(result['features'])} sub-basin boundaries for the five new folds.", flush=True)


def original_folds(labels, y, reference, archive=PRIOR, model_key="add"):
    path = archive / "india_holdout_predictions.csv.gz"
    saved = pd.read_csv(path, float_precision="round_trip").query("model_key == @model_key")
    assert saved.rid.is_unique
    assert list(dict.fromkeys(saved.region)) == reference["selection_regions"]
    scores = pd.read_csv(archive / "india_holdout_scores.csv").query("model_key == @model_key").set_index("region")
    for name, fold in saved.groupby("region", sort=False):
        holdout = labels.region.eq(name)
        excluded = labels.region.isin(reference["fit_exclusions"][name])
        train = ~(holdout | excluded)
        np.testing.assert_array_equal(np.flatnonzero(holdout), fold.rid)
        np.testing.assert_array_equal(y[holdout], fold.flood)
        assert int(train.sum()) == scores.loc[name, "training_rows"]
        yield fold[["rid", "region", "flood", "score"]], {
            "region": name, "kind": "original region", "test_rows": int(holdout.sum()),
            "train_rows": int(train.sum()), "additional_rows_excluded": int((~train & ~holdout).sum()),
            "test_events": ", ".join(sorted(labels.loc[holdout, "event"].unique())),
            "additional_regions_excluded": ", ".join(sorted(labels.loc[~train & ~holdout, "region"].unique())),
        }


def added_splits(labels, y):
    parts = pd.concat([pd.read_csv(WORK / file, usecols=["event", "hydrobasins_main_basin"])
                       for file in ROSTERS[1:]]).drop_duplicates()
    assert parts.event.is_unique
    basin_for_event = labels.event.map(parts.set_index("event").hydrobasins_main_basin)
    polygons = {}
    for feature in json.loads(BOUNDARIES.read_text())["features"]:
        polygons.setdefault(feature["properties"]["MAIN_BAS"], []).append(shapely.make_valid(shape(feature["geometry"])))
    coords = np.deg2rad(labels[["lat", "lon"]].to_numpy())
    new_folds = [
        *[(name, "urban-area event", basin, labels.event.eq(event)) for name, (basin, event) in URBAN.items()],
        *[(name, "river basin", basin, basin_for_event.eq(basin)) for name, basin in RIVERS.items()],
    ]
    for name, kind, basin, holdout in new_folds:
        assert holdout.any() and np.bincount(y[holdout], minlength=2).min() >= 300
        polygon = shapely.union_all(polygons[basin])
        same_basin = shapely.intersects_xy(polygon, labels.lon, labels.lat)
        # Keep the original test assignments and exclude basin overlaps from training.
        nearest = BallTree(coords[holdout], metric="haversine").query(coords, k=1)[0][:, 0] * EARTH_RADIUS_KM
        buffer = nearest <= BUFFER_KM
        train = ~(holdout | buffer | same_basin | basin_for_event.eq(basin))
        assert not (train & holdout).any() and nearest[train].min() > BUFFER_KM
        detail = {
            "region": name, "kind": kind, "main_basin_id": basin, "test_rows": int(holdout.sum()),
            "train_rows": int(train.sum()), "additional_rows_excluded": int((~train & ~holdout).sum()),
            "min_training_distance_km": float(nearest[train].min()),
            "test_events": ", ".join(sorted(labels.loc[holdout, "event"].unique())),
            "additional_regions_excluded": ", ".join(sorted(labels.loc[~train & ~holdout, "region"].unique())),
        }
        yield holdout, train, detail


def added_folds(x, labels, y):
    for holdout, train, detail in added_splits(labels, y):
        fit = estimator(15, leaf=1, columns=BASE).fit(x.loc[train], y[train])
        p = fit.predict_proba(x.loc[holdout])[:, 1]
        table = pd.DataFrame({"rid": np.flatnonzero(holdout), "region": detail["region"],
                              "flood": y[holdout], "score": p})
        print(detail["region"], detail["kind"], "trained", detail["train_rows"], "tested", detail["test_rows"], flush=True)
        yield table, detail


def cutoff_sweep(india):
    f1, balanced = [], []
    for _, fold in india.groupby("region", sort=False):
        observed = fold.flood.to_numpy(dtype=bool)
        calls = fold.score.to_numpy()[:, None] > CUTOFFS
        tp = calls[observed].sum(axis=0)
        fp = calls[~observed].sum(axis=0)
        f1.append(2 * tp / (tp + fp + observed.sum()))
        balanced.append((tp / observed.sum() + 1 - fp / (~observed).sum()) / 2)
    return pd.DataFrame({"cutoff": CUTOFFS, "mean_f1": np.mean(f1, axis=0),
                         "mean_balanced_accuracy": np.mean(balanced, axis=0)})


def lock():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    reference = json.loads((PRIOR / "india_model_lock.json").read_text())
    a = reference["models"]["add"]
    assert a["columns"] == BASE and a["training_rows"] == 150000 and a["cutoff"] == 0.24
    assert digest(WORK / a["model_path"]) == a["model_sha256"]
    x, labels, sources, _, _ = load_150k(write_roster=False)
    new, points, files = sample_file("india")
    assert x.index.equals(labels.index) and x.index.equals(new.index) and len(x) == 150_000
    np.testing.assert_allclose(labels[["lon", "lat"]], points, rtol=0, atol=1e-12)
    for path in [*sources, *files]:
        assert digest(path) == reference["inputs"][path.relative_to(WORK).as_posix()]
    x = x.join(new)[BASE]
    y = labels.flooded.to_numpy()
    original = list(original_folds(labels, y, reference))
    folds = [*original, *added_folds(x, labels, y)]
    india = pd.concat([part[0] for part in folds], ignore_index=True)
    assert len(folds) == 8 and india.rid.is_unique
    pd.DataFrame([part[1] for part in folds]).to_csv(RESULTS / "fold_audit.csv", index=False)
    point_path = RESULTS / "india_fold_predictions.csv.gz"
    india.to_csv(point_path, index=False)
    sweep = cutoff_sweep(india)
    sweep.to_csv(RESULTS / "india_cutoff_sweep.csv", index=False)
    cutoffs = {BASELINE: a["cutoff"]}
    for policy, objective in CRITERIA.items():
        target = sweep[objective]
        cutoffs[policy] = float(sweep.cutoff[np.isclose(target, target.max(), rtol=0, atol=1e-12)].max())
    records = [dict(policy=key, region=name, cutoff=cutoff, **metrics(fold.flood.to_numpy(), fold.score.to_numpy(), cutoff))
               for key, cutoff in cutoffs.items() for name, fold in india.groupby("region", sort=False)]
    pd.DataFrame(records).to_csv(RESULTS / "india_holdout_scores.csv", index=False)
    evidence = [point_path, BOUNDARIES, RESULTS / "fold_audit.csv", RESULTS / "india_cutoff_sweep.csv",
                RESULTS / "india_holdout_scores.csv", PRIOR / "india_model_lock.json", PRIOR / "india_holdout_predictions.csv.gz",
                *[WORK / file for file in ROSTERS]]
    manifest = {"model": a, "cutoffs": cutoffs, "criteria": CRITERIA,
                "selection_rule": "Mean across eight holdouts. Higher cutoff breaks ties. Flood is score > cutoff.",
                "original_folds": reference["selection_regions"], "urban_folds": URBAN, "river_basin_folds": RIVERS,
                "extra_fold_buffer_km": BUFFER_KM, "boundary_source": ASSET,
                "files": {path.relative_to(WORK).as_posix(): digest(path) for path in evidence}}
    temporary = RESULTS / "cutoffs.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(RESULTS / "india_cutoff_lock.json")
    print("Locked using India only.", cutoffs, flush=True)


def score():
    manifest = json.loads((RESULTS / "india_cutoff_lock.json").read_text())
    assert all(digest(WORK / file) == sha for file, sha in manifest["files"].items())
    assert digest(WORK / manifest["model"]["model_path"]) == manifest["model"]["model_sha256"]
    india = pd.read_csv(RESULTS / "india_fold_predictions.csv.gz", float_precision="round_trip")
    sweep = cutoff_sweep(india)
    for policy, objective in CRITERIA.items():
        target = sweep[objective]
        expected = sweep.cutoff[np.isclose(target, target.max(), rtol=0, atol=1e-12)].max()
        assert expected == manifest["cutoffs"][policy]
    summary = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'A'").set_index("site")
    models = {key: {"cutoff": cutoff} for key, cutoff in manifest["cutoffs"].items()}
    records = []
    for site in SITES:
        saved = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", float_precision="round_trip")
        y, p = saved.flood.to_numpy(), saved.A_score.to_numpy()
        assert saved.rid.is_unique and len(y) == summary.loc[site, "n"]
        assert int(y.sum()) == summary.loc[site, "actual_flood"]
        np.testing.assert_array_equal(p > manifest["cutoffs"][BASELINE], saved.A_call)
        rows = []
        for policy, cutoff in manifest["cutoffs"].items():
            m = metrics(y, p, cutoff)
            if policy == BASELINE:
                np.testing.assert_allclose([m[k] for k in ("accuracy", "roc_auc", "f1", "caught_flood", "false_alarms")],
                                           summary.loc[site, ["accuracy", "roc_auc", "f1", "caught_flood", "false_alarms"]].to_numpy(float),
                                           atol=1e-12, rtol=0)
            saved[f"{policy}_score"] = p
            saved[f"{policy}_call"] = (p > cutoff).astype(int)
            rows.append(dict(site=site, model=policy, cutoff=cutoff, actual_dry=len(y) - int(y.sum()), **m))
        verify_metrics(pd.DataFrame(rows), saved, models)
        records.extend(rows)
    data = pd.DataFrame(records)
    assert len(data) == 30 and not data.duplicated(["site", "model"]).any()
    draft = OUT.with_suffix(".tmp")
    data.to_csv(draft, index=False)
    draft.replace(OUT)
    print(data.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "f1", "recall"]].mean().to_string())
    print("Verified the India-only locks and all 30 model-cutoff-site comparisons.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["boundaries", "lock", "score"])
    stage = parser.parse_args().stage
    RESULTS.mkdir(exist_ok=True)
    {"boundaries": fetch_boundaries, "lock": lock, "score": score}[stage]()
