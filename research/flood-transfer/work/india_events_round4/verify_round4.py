"""Check the model lock, India cutoff search, and the reported external scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.neighbors import BallTree

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
from run_round4 import BUFFERED_RESULTS, RESULTS, SYLHET_BUFFER_EXCLUSIONS

EARLIER_ROSTERS = (
    "repo/data/processed/flood_dataset.csv",
    "india_basin_expansion/results/new_basin_training_roster.csv",
    "more_india_events/results/new_india_training_roster.csv",
    "india_events_round3/results/new_india_training_roster.csv",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_scores(lock, results, reference=WORK / "india_events_round3" / "results"):
    india = pd.read_csv(results / "india_holdout_predictions.csv.gz", float_precision="round_trip")
    grid = pd.read_csv(results / "india_cutoff_search.csv", float_precision="round_trip")
    for key, rows in grid.groupby("model_key"):
        groups = india[india.model_key.eq(key) & india.region.isin(lock["selection_regions"])].groupby("region")
        means = np.mean([[f1_score(part.flood, part.score > cutoff) for cutoff in rows.cutoff]
                         for _, part in groups], axis=0)
        np.testing.assert_allclose(means, rows.mean_region_f1, rtol=0, atol=1e-12)
        selected = rows.cutoff[np.isclose(means, means.max(), rtol=0, atol=1e-12)].max()
        assert selected == lock["models"][key]["cutoff"]

    external = pd.read_csv(results / "external_scores.csv", float_precision="round_trip")
    baseline = pd.read_csv(reference / "external_scores.csv", float_precision="round_trip")
    assert len(external) == 16 and external.groupby(["region", "model_key", "cutoff_policy"]).size().eq(1).all()
    for site, rows in external.groupby("region"):
        table = pd.read_csv(results / f"{site}_predictions.csv.gz", float_precision="round_trip")
        labels = table.flood.to_numpy()
        for row in rows.itertuples():
            values = table[f"{row.model_key}_score"].to_numpy()
            reference_key = row.model_key if row.cutoff_policy == "india_locked" else "baseline"
            assert row.cutoff == lock["models"][reference_key]["cutoff"]
            calls = values > row.cutoff
            if row.cutoff_policy == "india_locked":
                np.testing.assert_array_equal(calls, table[f"{row.model_key}_flood_call"])
            tn, fp, fn, tp = confusion_matrix(labels, calls, labels=[0, 1]).ravel()
            assert (tn, fp, fn, tp) == (row.true_negatives, row.false_alarms, row.missed_flood, row.caught_flood)
            measured = (accuracy_score(labels, calls), balanced_accuracy_score(labels, calls),
                        roc_auc_score(labels, values), f1_score(labels, calls))
            reported = (row.accuracy, row.balanced_accuracy, row.roc_auc, row.f1)
            np.testing.assert_allclose(measured, reported, rtol=0, atol=1e-12)
            if row.model_key == "baseline" and row.cutoff_policy == "india_locked":
                old = baseline.loc[baseline.region.eq(site) & baseline.model_key.eq("more") &
                                   baseline.cutoff_policy.eq("india_locked")].iloc[0]
                np.testing.assert_allclose(reported, old[["accuracy", "balanced_accuracy", "roc_auc", "f1"]].to_numpy(float),
                                           rtol=0, atol=1e-12)


def nearest_km(reference, query):
    columns = ["lat", "lon"]
    index = BallTree(np.deg2rad(reference[columns].to_numpy()), metric="haversine")
    return float(index.query(np.deg2rad(query[columns].to_numpy()), k=1)[0].min() * 6371.0088)


def verify_roster(lock, results):
    earlier = pd.concat([pd.read_csv(WORK / path, usecols=["lat", "lon", "event"])
                         for path in EARLIER_ROSTERS], ignore_index=True)
    new = pd.read_csv(results / "new_india_training_roster.csv")
    assert len(earlier) == lock["models"]["baseline"]["rows"]
    assert len(earlier) + len(new) == lock["models"]["more"]["rows"]
    counts = new.groupby(["event", "flooded"]).size().unstack()
    assert counts[0].equals(counts[1])
    assert not new.duplicated(["lon", "lat"]).any()
    assert nearest_km(earlier, new) >= 50
    for event, rows in new.groupby("event"):
        with np.load(HERE / "source" / f"{event}.npz") as source:
            assert (source["in_india"][rows.source_row, rows.source_col] == 1).all()
    sylhet = pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=["lat", "lon"])
    whole_roster = pd.concat([earlier, new], ignore_index=True)
    distances = whole_roster.groupby("event").apply(lambda rows: nearest_km(sylhet, rows), include_groups=False)
    near_events = set(distances[distances < 50].index)
    assert near_events == (set() if results == BUFFERED_RESULTS else set(SYLHET_BUFFER_EXCLUSIONS))
    distances.rename("nearest_sylhet_test_cell_km").to_csv(results / "sylhet_event_distances.csv")
    print(f"Nearest training cell to Sylhet is {distances.min():.2f} km away.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sylhet-buffer", action="store_true")
    results = BUFFERED_RESULTS if parser.parse_args().sylhet_buffer else RESULTS
    lock = json.loads((results / "india_model_lock.json").read_text())
    assert len(lock["features"]) == 16  # Aspect uses two columns for one predictor family.
    for entry in lock["models"].values():
        assert sha256(WORK / entry["model_path"]) == entry["model_sha256"]
    for file, digest in lock["input_sha256"].items():
        assert sha256(WORK / file) == digest
    verify_roster(lock, results)
    verify_scores(lock, results)
    print("Verified India cutoff selection, model and input hashes, and all 16 external score rows.")
