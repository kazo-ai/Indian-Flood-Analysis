"""Lock D, E and F on Indian holdouts, then compare with A on the 12 frozen rosters."""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from features import (BASE, DENSITY, EXTRA, HERE, NEW, PRIOR, RAIN, SAMPLERS, SOIL,
                      SITES, WATER, WORK, digest, locations, sample_file)
from run_trial import india_comparison, metrics
from score import load_test
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from verify_trial import verify_india

RESULTS = HERE / "results"
OUT = WORK.parent / "outputs/india_150k_DEF_12_sites.csv"
REMOVED = ("rainfall", "aspect_east", "aspect_north", "curvature")
ADDED = [*NEW, WATER, DENSITY, SOIL]
FEATURES = {
    "baseline": BASE,
    "D": BASE + ADDED,
    "E": [name for name in BASE if name not in REMOVED] + ADDED,
}
FEATURES["F"] = FEATURES["E"] + [RAIN]
NAMES = {
    "baseline": "A - original 17",
    "D": "Add stream order, Curve Number, distance to water, drainage density and topsoil conductivity",
    "E": "D minus annual rainfall, aspect and curvature",
    "F": "E plus relative three-day rainfall extreme",
}
COUNTS = {"A": 17, "D": 22, "E": 19, "F": 20}


def check_lock():
    lock = json.loads((RESULTS / "india_model_lock.json").read_text())
    assert lock["selection_regions"] == ["Assam", "Bihar", "Kerala"]
    assert set(lock["models"]) == set(FEATURES)
    assert all(digest(WORK / name) == sha for name, sha in lock["inputs"].items())
    verify_india(lock, features=FEATURES, results=RESULTS)
    assert lock["models"]["baseline"]["cutoff"] == 0.24
    return lock


def fit():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    india_comparison(reference=PRIOR, reference_key="add", feature_sets=FEATURES, names=NAMES,
                     samplers=(sample_file, EXTRA, *SAMPLERS.values()), results=RESULTS,
                     replaced=[*REMOVED])
    check_lock()


def load_sites():
    for name in SITES:
        features, data = load_test(name)
        coords = locations(name)
        for fetch in SAMPLERS.values():
            predictors, _, _ = fetch(name, locations=coords)
            assert features.index.equals(predictors.index)
            features = features.join(predictors)
        yield name, (features, data)


def evaluate(locked):
    all_sites = dict(load_sites())
    rows = []
    for key, config in locked.items():
        path = WORK / config["model_path"]
        assert digest(path) == config["model_sha256"] and config["training_rows"] == 150_000
        model = joblib.load(path)
        assert list(model.feature_names_in_) == config["columns"]
        cutoff = config["cutoff"]
        for site, (x, data) in all_sites.items():
            scores = model.predict_proba(x[config["columns"]].astype(float))[:, 1]
            if key == "A":
                np.testing.assert_allclose(scores, data.prior_score, atol=1e-12, rtol=0)
            data[key + "_score"] = scores
            data[key + "_call"] = (scores > cutoff).astype(int)
            y = data.flood.to_numpy()
            result = metrics(y, scores, cutoff)
            rows.append(dict(site=site, model=key, predictors=COUNTS[key], cutoff=cutoff,
                             actual_dry=len(y) - y.sum(), **result))
            print(key, site, f"accuracy {result['accuracy']:.4f}", flush=True)
        del model
    for site, (_, data) in all_sites.items():
        data.to_csv(RESULTS / f"{site}_predictions.csv.gz", index=False)
    scores = pd.DataFrame(rows)
    scores["site"] = pd.Categorical(scores.site, categories=SITES, ordered=True)
    scores = scores.sort_values(["site", "model"])
    fields = ["site", "model", "predictors", "cutoff", "accuracy", "roc_auc", "f1", "caught_flood",
              "actual_flood", "false_alarms", "actual_dry", "missed_flood", "true_negatives",
              "n", "recall", "balanced_accuracy"]
    draft = OUT.with_suffix(".tmp")
    scores[fields].to_csv(draft, index=False)
    verify(draft, locked)
    draft.replace(OUT)


def verify(path, locked):
    result = pd.read_csv(path, float_precision="round_trip")
    assert len(result) == len(SITES) * len(locked) and not result.duplicated(["site", "model"]).any()
    prior = pd.read_csv(WORK.parent / "outputs/india_150k_ABC_12_sites.csv").query("model == 'A'").set_index("site")
    for site in SITES:
        points = pd.read_csv(RESULTS / f"{site}_predictions.csv.gz", float_precision="round_trip")
        np.testing.assert_array_equal(points.rid, np.arange(len(points)))
        y = points.flood.to_numpy()
        assert y.sum() == prior.loc[site, "actual_flood"] and len(y) == prior.loc[site, "n"]
        rows = result[result.site == site]
        assert set(rows.model) == set(locked)
        for row in rows.itertuples():
            assert row.cutoff == locked[row.model]["cutoff"]
            scores = points[row.model + "_score"]
            calls = scores > row.cutoff
            np.testing.assert_array_equal(calls, points[row.model + "_call"])
            tn, fp, fn, tp = confusion_matrix(y, calls, labels=[0, 1]).ravel()
            assert (tp, fp, fn, tn) == (row.caught_flood, row.false_alarms, row.missed_flood, row.true_negatives)
            measured = [accuracy_score(y, calls), roc_auc_score(y, scores), f1_score(y, calls)]
            np.testing.assert_allclose(measured, [row.accuracy, row.roc_auc, row.f1], rtol=0, atol=1e-12)
            if row.model == "A":
                np.testing.assert_allclose(measured, prior.loc[site, ["accuracy", "roc_auc", "f1"]].to_numpy(float),
                                           rtol=0, atol=1e-12)
    print(f"Verified all {len(result)} model and site combinations.", flush=True)
    print(result.groupby("model")[["accuracy", "roc_auc", "f1", "recall"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score", "verify"])
    stage = parser.parse_args().stage
    if stage == "lock":
        fit()
    else:
        locked = check_lock()["models"]
        selected = {"A": locked["baseline"], **{key: locked[key] for key in ("D", "E", "F")}}
        if stage == "score":
            evaluate(selected)
        else:
            verify(OUT, selected)
