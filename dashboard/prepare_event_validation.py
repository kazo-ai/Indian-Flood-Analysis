"""Cross-validate the A/E configurations on the 45 archived Indian event groups."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import sklearn
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from prepare_training_events import EXPANSIONS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dashboard/data"
FOLDS = 5
BUFFER_KM = 30
SAMPLES_PER_CLASS = 40
REPEATS = 3
EARTH_RADIUS_KM = 6371.0088
THRESHOLDS = np.arange(5, 96)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_roster(work, training):
    paths = [work / "repo/data/processed/flood_dataset.csv"]
    for size, stage in EXPANSIONS.items():
        name = "new_basin_training_roster.csv" if size == 38_082 else "new_india_training_roster.csv"
        paths.append(work / stage / "results" / name)
    fields = ["event", "lon", "lat", "flooded"]
    roster = pd.concat([pd.read_csv(path, usecols=fields) for path in paths], ignore_index=True)
    receipt = json.loads((work / "river_predictor_trial/sampled/india.json").read_text())
    coordinates = roster[["lon", "lat"]].to_numpy(dtype="<f8").tobytes()
    assert hashlib.sha256(coordinates).hexdigest() == receipt["coordinate_sha256"]
    np.testing.assert_array_equal(training.rid, np.arange(len(roster)))
    np.testing.assert_array_equal(training.flood, roster.flooded)
    inventory = pd.read_csv(DATA / "india_training_events.csv").set_index("event")
    pd.testing.assert_series_equal(roster.groupby("event").size(), inventory.rows.sort_index(),
                                   check_names=False)
    return roster


def holdout_splits(roster):
    # Unit-sphere coordinates let the tree enforce a 30 km great-circle buffer.
    lon, lat = np.deg2rad(roster[["lon", "lat"]].to_numpy()).T
    coords = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    buffer = 2 * np.sin(BUFFER_KM / (2 * EARTH_RADIUS_KM))
    groups = roster.event.replace({"assam_2020": "assam", "assam_2022": "assam"})
    splits = []
    for train, test in GroupKFold(FOLDS).split(coords, roster.flooded, groups):
        nearest, _ = cKDTree(coords[test]).query(coords[train], workers=2)
        retained = train[nearest > buffer]
        assert not set(roster.event.iloc[retained]) & set(roster.event.iloc[test])
        splits.append((retained, test, len(train) - len(retained)))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test, _ in splits])),
                                  np.arange(len(roster)))
    return splits


def permutation_scores(model, inputs, sample, columns, seed):
    generator = np.random.default_rng(seed)
    x = inputs.loc[sample.index].reset_index(drop=True)
    y = sample.flooded.to_numpy()
    baseline = roc_auc_score(y, model.predict_proba(x)[:, 1])
    event_indices = list(sample.reset_index(drop=True).groupby("event").indices.values())
    rows = []
    for column in columns:
        if column == "aspect_north":
            continue
        family = ["aspect_east", "aspect_north"] if column == "aspect_east" else [column]
        values = x[family].to_numpy(copy=True)
        for _ in range(REPEATS):
            shuffled = values.copy()
            for indices in event_indices:
                shuffled[indices] = values[generator.permutation(indices)]
            x.loc[:, family] = shuffled
            score = roc_auc_score(y, model.predict_proba(x)[:, 1])
            rows.append((column, baseline - score))
        x.loc[:, family] = values
    pd.testing.assert_frame_equal(x, inputs.loc[sample.index].reset_index(drop=True))
    return rows


def build_event_validation(work, transfer):
    manifest = json.loads((transfer / "models.json").read_text())
    snapshot = manifest["training_snapshot"]
    path = transfer / snapshot["path"]
    assert checksum(path) == snapshot["sha256"]
    training = pd.read_csv(path, float_precision="round_trip")
    roster = verified_roster(work, training)
    truth = training.flood.to_numpy(dtype=bool)
    splits = holdout_splits(roster)
    protocols, counts, metrics, importance = [], [], [], []
    configurations = {}
    for name, release in manifest["models"].items():
        checkpoint = transfer / release["path"]
        assert checksum(checkpoint) == release["sha256"]
        configurations[name] = clone(joblib.load(checkpoint)).set_params(extratreesclassifier__n_jobs=6)

    for fold, (train, test, buffered) in enumerate(splits, start=1):
        held = roster.iloc[test]
        sample = held.groupby(["event", "flooded"], sort=True).sample(SAMPLES_PER_CLASS, random_state=42)
        protocols.append(dict(fold=fold, training_rows=len(train), held_out_rows=len(test),
                              buffered_training_rows=buffered, events=sorted(held.event.unique())))
        for name, release in manifest["models"].items():
            model = clone(configurations[name])
            inputs = training[release["columns"]]
            model.fit(inputs.iloc[train], truth[train])
            held = held.assign(score=model.predict_proba(inputs.iloc[test])[:, 1])
            print(f"Fold {fold} · {name} · {len(train):,} fit rows, {len(test):,} test rows", flush=True)
            for event, points in held.groupby("event"):
                reference = points.flooded.to_numpy(dtype=bool)
                scores = points.score.to_numpy()
                calls = scores[:, None] > THRESHOLDS[None, :] / 100
                caught = calls[reference].sum(axis=0)
                alarms = calls[~reference].sum(axis=0)
                counts.append(pd.DataFrame({
                    "model": name, "event": event, "cutoff_percent": THRESHOLDS,
                    "actual_flood": reference.sum(), "actual_dry": (~reference).sum(),
                    "caught_flood": caught, "false_alarms": alarms,
                }))
                metrics.append(dict(model=name, event=event, fold=fold, roc_auc=roc_auc_score(reference, scores)))
            importance.extend((name, fold, feature, loss) for feature, loss in
                              permutation_scores(model, inputs, sample, release["columns"], 42 + fold))
            del model
            gc.collect()

    pd.concat(counts, ignore_index=True).to_csv(DATA / "india_event_cutoff_counts.csv", index=False)
    pd.DataFrame(metrics).to_csv(DATA / "india_event_auc.csv", index=False)
    pd.DataFrame(importance, columns=["model", "fold", "family", "auc_drop"]).to_csv(
        DATA / "ae_predictor_importance.csv", index=False)
    receipt = dict(training_snapshot=snapshot["sha256"], scikit_learn=sklearn.__version__,
                   buffer_km=BUFFER_KM, permutation_rows_per_class_per_event=SAMPLES_PER_CLASS,
                   permutation_repeats=REPEATS, folds=protocols)
    (DATA / "india_event_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--transfer", default=ROOT / "research/flood-transfer", type=Path)
    args = parser.parse_args()
    build_event_validation(args.work, args.transfer)
