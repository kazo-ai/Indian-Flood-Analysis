"""Recompute archived India selection and external metrics from point scores."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from run_trial import BASELINE, FEATURES, RESULTS, WORK, digest


def verify_india(lock, *, features=FEATURES, results=RESULTS):
    india = pd.read_csv(results / "india_holdout_predictions.csv.gz", float_precision="round_trip")
    sweep = pd.read_csv(results / "india_cutoff_search.csv", float_precision="round_trip")
    ranking = {}
    for key, specification in lock["models"].items():
        held_out = list(india.loc[india.model_key.eq(key)].groupby("region"))
        assert sorted(region for region, _ in held_out) == sorted(lock["selection_regions"])
        assert specification["columns"] == features[key]
        assert digest(WORK / specification["model_path"]) == specification["model_sha256"]
        auc = np.mean([roc_auc_score(part.flood, part.score) for _, part in held_out])
        np.testing.assert_allclose(auc, specification["mean_india_auc"], rtol=0, atol=1e-12)
        rows = sweep.loc[sweep.model_key.eq(key)]
        f1 = np.mean([[f1_score(part.flood, part.score > cutoff) for cutoff in rows.cutoff]
                      for _, part in held_out], axis=0)
        np.testing.assert_allclose(f1, rows.mean_region_f1, rtol=0, atol=1e-12)
        selected = rows.cutoff[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)].max()
        assert selected == specification["cutoff"]
        np.testing.assert_allclose(f1.max(), specification["mean_india_f1"], rtol=0, atol=1e-12)
        ranking[key] = (round(float(auc), 12), round(float(f1.max()), 12))
    assert max(ranking, key=ranking.get) == lock["india_selected_model"]


def verify_external(lock, *, reference=BASELINE, reference_key="more", results=RESULTS):
    scores = pd.read_csv(results / "external_scores.csv", float_precision="round_trip")
    previous = pd.read_csv(reference / "external_scores.csv", float_precision="round_trip")
    assert len(scores) == 8 * len(lock["models"])
    assert scores.groupby(["region", "model_key", "cutoff_policy"]).size().eq(1).all()
    for site, rows in scores.groupby("region"):
        points = pd.read_csv(results / f"{site}_predictions.csv.gz", float_precision="round_trip")
        y = points.flood.to_numpy()
        for row in rows.itertuples():
            probabilities = points[f"{row.model_key}_score"].to_numpy()
            cutoff_key = row.model_key if row.cutoff_policy == "india_locked" else "baseline"
            assert row.cutoff == lock["models"][cutoff_key]["cutoff"]
            calls = probabilities > row.cutoff
            if row.cutoff_policy == "india_locked":
                np.testing.assert_array_equal(calls, points[f"{row.model_key}_flood_call"])
            tn, fp, fn, tp = confusion_matrix(y, calls, labels=[0, 1]).ravel()
            assert (tn, fp, fn, tp) == (row.true_negatives, row.false_alarms, row.missed_flood, row.caught_flood)
            measured = (accuracy_score(y, calls), balanced_accuracy_score(y, calls),
                        roc_auc_score(y, probabilities), f1_score(y, calls))
            expected = (row.accuracy, row.balanced_accuracy, row.roc_auc, row.f1)
            np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-12)
            if row.model_key == "baseline" and row.cutoff_policy == "india_locked":
                old = previous.loc[previous.region.eq(site) & previous.model_key.eq(reference_key) &
                                   previous.cutoff_policy.eq("india_locked")].iloc[0]
                np.testing.assert_allclose(expected, old[["accuracy", "balanced_accuracy", "roc_auc", "f1"]].to_numpy(float),
                                           rtol=0, atol=1e-12)


if __name__ == "__main__":
    lock = json.loads((RESULTS / "india_model_lock.json").read_text())
    assert all(digest(WORK / path) == expected for path, expected in lock["inputs"].items())
    verify_india(lock)
    verify_external(lock)
    print("Verified India-only selection, three model files, and all 24 external score rows.")
