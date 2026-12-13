"""Refit the original and expanded India-only Extra Trees models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import BallTree

from prepare_points import COHORTS, SAMPLES

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
RESULTS = HERE / "results"
LEGACY = WORK / "locked_transfer/sampled"
BASELINE_PREDICTIONS = WORK / "rainfall_ablation/results/baseline_holdout_predictions.csv.gz"
ORIGINAL_REGIONS = {"assam_2020": "Assam", "assam_2022": "Assam",
                    "bihar_2020": "Bihar", "kerala_2018": "Kerala"}
NAMES = {"baseline": "Original India events", "expanded": "Expanded India events"}
PLACES = ("laos", "yangon", "yeoju", "sylhet")
LOCK = RESULTS / "india_model_lock.json"

sys.path.insert(0, str(WORK / "locked_transfer"))
from benchmark_locked import CUTOFFS, DEFAULT_INDIA, GROUPS, all_thresholds, digest, estimator, load_features, summarize


def india_data(*, write_roster=True):
    legacy = load_features("india", LEGACY)[GROUPS[15]]
    original = pd.read_csv(DEFAULT_INDIA, usecols=["lon", "lat", "event", "flooded"])
    assert original.index.equals(legacy.index) and len(original) == 32000
    original["region"] = original.event.map(ORIGINAL_REGIONS)
    input_paths = [DEFAULT_INDIA, LEGACY / "india.csv", WORK / "laos_shared/sampled/india.csv", BASELINE_PREDICTIONS]
    tables, rosters = [legacy], [original.assign(is_original=True)]
    coordinates = np.deg2rad(original[["lat", "lon"]].to_numpy())
    old_tree = BallTree(coordinates, metric="haversine")
    lineage, retained = [], []
    for event, (basin, region, dates) in COHORTS.items():
        label_path = SAMPLES / f"{event}_labels.csv"
        sample_path = SAMPLES / f"{event}.csv"
        meta_path = SAMPLES / f"{event}_features.json"
        meta = json.loads(meta_path.read_text())
        assert digest(label_path) == meta["label_sha256"] and digest(sample_path) == meta["feature_sha256"]
        added = load_features(event, SAMPLES)[GROUPS[15]]
        labels = pd.read_csv(label_path, index_col="rid")
        assert labels.index.equals(added.index) and labels.region.eq(region).all() and labels.event.eq(event).all()
        assert labels.hydrobasins_main_basin.eq(basin).all() and labels.flooded.isin([0, 1]).all()
        assert labels.flooded.sum() * 2 == len(labels) and len(labels) == meta["rows"]
        complete = labels.loc[added.notna().all(axis=1)]
        counts = complete.flooded.value_counts()
        assert set(counts.index) == {0, 1}
        per_class = int(counts.min())
        kept = complete.groupby("flooded").sample(n=per_class, random_state=42).sort_index()
        retained.append(kept)
        added = added.loc[kept.index]
        ll = np.deg2rad(labels[["lat", "lon"]].to_numpy())
        nearest = float(old_tree.query(ll, k=1)[0].min() * 6371.0088)
        assert nearest > 50
        lineage.append(dict(event=event, region=region, dates=dates, points=len(kept),
                            flood_points=per_class, hydrobasins_main_basin=basin,
                            requested_sample_rows=len(labels), incomplete_covariate_rows=len(labels) - len(complete),
                            complete_flood_points=int(counts[1]), complete_dry_points=int(counts[0]),
                            nearest_original_point_km=nearest))
        tables.append(added)
        rosters.append(kept[["lon", "lat", "event", "flooded", "region"]].assign(is_original=False))
        input_paths.extend([label_path, sample_path, meta_path, SAMPLES / f"{event}_labels.json"])
        print(f"{region}: {len(kept):,} retained points, at least {nearest:.0f} km from original samples.", flush=True)
    assert len({entry["hydrobasins_main_basin"] for entry in lineage}) == len(lineage)
    if write_roster:
        pd.concat(retained).to_csv(RESULTS / "new_basin_training_roster.csv")
    return (pd.concat(tables, ignore_index=True), pd.concat(rosters, ignore_index=True), input_paths, lineage)


def metrics(y, p, cutoff):
    values = summarize(y, p, cutoff)
    values["balanced_accuracy"] = balanced_accuracy_score(y, p > cutoff)
    return values


def train_and_lock():
    x, labels, input_paths, lineage = india_data()
    y = labels.flooded.to_numpy()
    old = labels.is_original.to_numpy()
    old_regions = set(ORIGINAL_REGIONS.values())
    baseline = pd.read_csv(BASELINE_PREDICTIONS, float_precision="round_trip")
    assert np.array_equal(baseline.rid, labels.index[old])
    assert np.array_equal(baseline.event, labels.event[old]) and np.array_equal(baseline.flood, y[old])
    masks = {r: labels.region.eq(r).to_numpy() for r in labels.region.unique()}
    full_baseline = estimator(15, leaf=1).fit(x.loc[old], y[old])
    predictions, event_metrics, sweep, settings = [], [], [], {}
    for key, name in NAMES.items():
        is_baseline = key == "baseline"
        by_region = {}
        for region, hold in masks.items():
            if is_baseline:
                if region in old_regions:
                    p = baseline.score.to_numpy()[hold[old]]
                else:
                    p = full_baseline.predict_proba(x.loc[hold])[:, 1]
                fit_rows = int((old & ~hold).sum())
            else:
                model = estimator(15, leaf=1).fit(x.loc[~hold], y[~hold])
                p = model.predict_proba(x.loc[hold])[:, 1]
                fit_rows = int((~hold).sum())
            by_region[region] = (p, fit_rows)
            print(f"{name}: finished India holdout {region}.", flush=True)
        grid = np.mean([all_thresholds(y[masks[r]], by_region[r][0]) for r in sorted(old_regions)], axis=0)
        best = np.flatnonzero(np.isclose(grid, grid.max(), rtol=0, atol=1e-12))[-1]
        threshold = float(CUTOFFS[best])
        if is_baseline:
            assert threshold == .37
        for region, hold in masks.items():
            p, fit_rows = by_region[region]
            prediction = labels.loc[hold, ["event", "region", "flooded"]].copy()
            prediction.insert(0, "rid", np.flatnonzero(hold))
            prediction["model_key"] = key
            prediction["score"] = p
            predictions.append(prediction)
            event_metrics.append(dict(model_key=key, region=region, cutoff_selection=region in old_regions,
                                      training_rows=fit_rows, cutoff=threshold, **metrics(y[hold], p, threshold)))
        sweep.extend(dict(model_key=key, cutoff=t, mean_flood_f1=v) for t, v in zip(CUTOFFS, grid))
        final = full_baseline if is_baseline else estimator(15, leaf=1).fit(x, y)
        model_path = RESULTS / f"{key}.joblib"
        temporary = model_path.with_suffix(".tmp")
        joblib.dump(final, temporary, compress=3)
        temporary.replace(model_path)
        settings[key] = dict(name=name, cutoff=threshold, training_rows=int(old.sum()) if is_baseline else len(y),
                             model_sha256=digest(model_path), india_mean_flood_f1=float(grid[best]))
        print(f"{name}: refit on {settings[key]['training_rows']:,} India rows, cutoff {threshold:.2f}.", flush=True)

    pd.concat(predictions, ignore_index=True).to_csv(RESULTS / "india_holdout_predictions.csv.gz", index=False)
    pd.DataFrame(event_metrics).to_csv(RESULTS / "india_holdout_scores.csv", index=False)
    pd.DataFrame(sweep).to_csv(RESULTS / "india_cutoff_search.csv", index=False)
    pd.DataFrame(lineage).to_csv(RESULTS / "new_basin_samples.csv", index=False)
    data = {
        "models": settings, "features": GROUPS[15], "selection_regions": sorted(old_regions),
        "cutoff_rule": "Maximize average flood F1 over the same original Assam, Bihar and Kerala region holdouts. "
                       "The larger cutoff breaks ties. Scores strictly above cutoff are called flooded.",
        "new_sample_rule": "Keep only complete 15-predictor rows then sample equal class counts in each new basin "
                           "with seed 42. The original training rows use the original preprocessing.",
        "input_sha256": {p.relative_to(WORK).as_posix(): digest(p) for p in input_paths},
        "new_basin_samples": lineage,
    }
    temporary = LOCK.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(LOCK)
    print(f"India lock checksum: {digest(LOCK)}", flush=True)


def score_external():
    lock = json.loads(LOCK.read_text())
    assert lock["features"] == GROUPS[15]
    assert all(digest(WORK / name) == expected for name, expected in lock["input_sha256"].items())
    models = {}
    for key, spec in lock["models"].items():
        model_path = RESULTS / f"{key}.joblib"
        assert digest(model_path) == spec["model_sha256"]
        models[key] = joblib.load(model_path)
    sys.path.insert(0, str(WORK))
    from h2_external.run import external_data

    rows = []
    for region in PLACES:
        x, y = external_data(region)
        predictions = pd.DataFrame(dict(rid=x.index, flood=y))
        for key, model in models.items():
            p = model.predict_proba(x[lock["features"]])[:, 1]
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            threshold = lock["models"][key]["cutoff"]
            predictions[f"{key}_score"] = p
            predictions[f"{key}_flood_call"] = (p > threshold).astype(int)
            for mode, cutoff in (("india_locked", threshold), ("common_0.37", .37)):
                rows.append(dict(region=region, model_key=key, model=NAMES[key], cutoff_policy=mode,
                                 cutoff=cutoff, **metrics(y, p, cutoff)))
            print(rows[-2], flush=True)
        reference = pd.read_csv(WORK / f"h2_external/results/{region}_predictions.csv.gz", float_precision="round_trip")
        assert np.array_equal(reference.rid, predictions.rid) and np.array_equal(reference.flood, y)
        np.testing.assert_allclose(reference.extra_trees_score, predictions.baseline_score, rtol=0, atol=1e-12)
        predictions.to_csv(RESULTS / f"{region}_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    RESULTS.mkdir(exist_ok=True)
    {"lock": train_and_lock, "score": score_external}[parser.parse_args().stage]()
