"""Reproduce the archived 100k Extra Trees fit and extend its site coverage."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

from dashboard.data_sources import EXTENDED_100K_RESULTS, MODEL_MANIFEST, TRANSFER
from dashboard.prepare_scorecard_cutoffs import summarize

PREDICTIONS = "extra_trees_100k_additional"


def read_new_site(work, site, load_features, digest):
    if site == "bonn":
        directory = work / "germany_2021"
        protocol = json.loads((directory / "protocol.json").read_text())
        features, labels = directory / "bonn_features.csv", directory / "bonn_test_points.csv"
        assert digest(features) == protocol["feature_sha256"]
        assert digest(labels) == protocol["label_sha256"]
        frame = pd.read_csv(features, index_col="rid", float_precision="round_trip")
        points = pd.read_csv(labels, index_col="rid", usecols=["rid", "flood"])
        prediction = directory / "predictions.csv"
    else:
        directory = work / "eight_external_150k" / "points"
        metadata = json.loads((directory / f"{site}_features.json").read_text())
        features, labels = directory / f"{site}.csv", directory / f"{site}_labels.csv"
        assert digest(features) == metadata["feature_sha256"] and digest(labels) == metadata["label_sha256"]
        frame = load_features(site, directory)
        points = pd.read_csv(labels, index_col="rid", usecols=["rid", "flood"])
        prediction = work / "india_def_150k" / "results" / f"{site}_predictions.csv.gz"
    reference = pd.read_csv(prediction, index_col="rid", usecols=["rid", "flood"])
    assert frame.index.equals(points.index)
    pd.testing.assert_frame_equal(points, reference)
    return frame, points.flood.to_numpy(dtype=bool)


def refit_100k(work):
    assert sklearn.__version__ == MODEL_MANIFEST["versions"]["scikit-learn"]
    sys.path[:0] = [str(work / "india_events_100k"), str(work)]
    from run_100k import load_100k
    from run_more import digest, estimator

    archive = work / "india_events_100k" / "results"
    locks = json.loads((archive / "india_model_lock.json").read_text())
    record = locks["models"]["more"]
    columns, cutoff = locks["features"], record["cutoff"]
    assert all(digest(work / path) == expected for path, expected in locks["input_sha256"].items())
    x, labels, _, _, _ = load_100k(write_roster=False)
    assert len(x) == record["rows"] == 100_000 and list(x.columns) == columns and cutoff == 0.26

    print("Refitting Extra Trees on the verified 100,000 archived India rows.", flush=True)
    model = estimator(15, leaf=1).fit(x, labels.flooded.to_numpy())
    with TemporaryDirectory(prefix="scorecard-100k-", dir=work) as temporary:
        path = Path(temporary) / "refit.joblib"
        joblib.dump(model, path, compress=3)
        model_sha256 = digest(path)
    print(f"Refit checkpoint matches the archived hash: {model_sha256 == record['model_sha256']}", flush=True)
    return model, model_sha256, columns, cutoff


def generate(work, output):
    model, model_sha256, columns, cutoff = refit_100k(work)
    from run_more import digest, load_features
    from extract_common import yeoju_points
    from h2_external.run import external_data

    archive = work / "india_events_100k" / "results"
    record = json.loads((archive / "india_model_lock.json").read_text())["models"]["more"]
    older_sites = ("laos", "yeoju", "yangon", "sylhet")
    for site in older_sites:
        if site == "yeoju":
            frame = load_features(site, work / "locked_transfer" / "sampled")
            path = work / "valley_clay_150k" / "Yeoju_reproducibility.zip"
            assert digest(path) == "0aeba219ee4a6b650599e43e95fb6f430d3b2defdb639ec10498ecee54b06adf"
            truth = yeoju_points(path, verify_labels=True).flood.to_numpy()
        else:
            frame, truth = external_data(site)
        older = pd.read_csv(archive / f"{site}_predictions.csv.gz",
                            index_col="rid", float_precision="round_trip")
        assert frame.index.equals(older.index)
        np.testing.assert_array_equal(truth, older.flood)
        scores = model.predict_proba(frame[columns])[:, 1]
        np.testing.assert_allclose(scores, older.more_score, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(scores > cutoff, older.more_flood_call)
        print(f"{site}: reproduced every saved probability and cutoff decision.", flush=True)

    destination = work / PREDICTIONS
    destination.mkdir(exist_ok=True)
    results = []
    released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"])
    for site in [*dict.fromkeys(released.site), "bonn"]:
        if site in older_sites:
            continue
        frame, flood = read_new_site(work, site, load_features, digest)
        scores = model.predict_proba(frame[columns].astype(float))[:, 1]
        metrics = summarize(flood, scores, cutoff)
        results.append(dict(site=site, model="100k", cutoff=cutoff, **metrics,
                            roc_auc=roc_auc_score(flood, scores), refit_sha256=model_sha256,
                            matches_archived_checkpoint=model_sha256 == record["model_sha256"]))
        table = pd.DataFrame(dict(flood=flood.astype(int), more_score=scores), index=frame.index)
        table.to_csv(destination / f"{site}_predictions.csv.gz")
        print(f"{site}: {metrics['accuracy']:.2%} at the India-locked cutoff.", flush=True)

    assert len(results) == 9
    pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Original workspace work directory.")
    parser.add_argument("--output", type=Path, default=EXTENDED_100K_RESULTS)
    args = parser.parse_args()
    generate(args.work.resolve(), args.output)
