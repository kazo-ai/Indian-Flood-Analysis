"""Verify the additional cells, India-only cutoff selection, and external metrics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.neighbors import BallTree

from prepare_extra import (
    COORDINATES, DATA, FRESH, ROSTERS, SOURCE_COORDINATES, label_masks, location_keys, rosters, source_events,
)
from run_scale import CUTOFFS, PLACES, PRIOR, RESULTS, SIZES, WORK, digest


def check_additions():
    tables = rosters()
    supplement = pd.read_csv(DATA / "india_added_locations.csv", index_col="rid", float_precision="round_trip")
    base = pd.read_csv(DATA / "india_added_base.csv", index_col="rid")
    original = pd.concat(tables, ignore_index=True)
    assert len(original) == 150_000
    new = location_keys(supplement)
    assert new.is_unique and not new.isin(location_keys(original)).any()
    assert len(supplement) == 50_000 and supplement.index.equals(base.index) and base.notna().all().all()
    counts = supplement.groupby(["event", "flooded"]).size().unstack()
    assert counts[0].equals(counts[1]) and counts.sum().to_dict() == {0: 25_000, 1: 25_000}
    plan = pd.read_csv(DATA / "addition_plan.csv").set_index("event").sort_index()
    assert counts.sum(axis=1).equals(plan.added_rows)
    sylhet = pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=COORDINATES)
    sylhet_tree = BallTree(np.deg2rad(sylhet[COORDINATES]), metric="haversine")
    folders = {event: folder for folder, event, _ in source_events(tables)}
    stage_ids = {Path(path).parts[0]: stage for stage, path in enumerate(ROSTERS)}
    trees = {stage: BallTree(np.deg2rad(pd.concat(tables[:stage])[COORDINATES]), metric="haversine")
             for stage in range(2, len(tables))}
    verified = []
    for event, chosen in supplement.groupby("event"):
        folder = folders[event]
        receipt = json.loads((folder / "samples" / f"{event}_labels.json").read_text())
        ix = (chosen.source_row.to_numpy(), chosen.source_col.to_numpy())
        with np.load(folder / "source" / f"{event}.npz") as grid:
            masks = label_masks(grid, receipt)
        for label in (0, 1):
            assert masks[label][ix][chosen.flooded.eq(label)].all()
        dx, _, x0, _, dy, y0 = receipt["transform"]
        np.testing.assert_allclose(chosen.lon, x0 + (chosen.source_col + .5) * dx, rtol=0, atol=1e-10)
        np.testing.assert_allclose(chosen.lat, y0 + (chosen.source_row + .5) * dy, rtol=0, atol=1e-10)
        coordinates = np.deg2rad(chosen[COORDINATES])
        nearest_prior = float(trees[stage_ids[folder.name]].query(coordinates, k=1)[0].min() * 6371.0088)
        assert nearest_prior >= 50
        nearest_sylhet = float(sylhet_tree.query(coordinates, k=1)[0].min() * 6371.0088)
        extracted = chosen.loc[chosen.origin.eq("new_extraction")]
        if len(extracted):
            previously_extracted = pd.read_csv(folder / "samples" / f"{event}_labels.csv")
            assert not pd.MultiIndex.from_frame(extracted[SOURCE_COORDINATES]).isin(
                pd.MultiIndex.from_frame(previously_extracted[SOURCE_COORDINATES])).any()
            expected = pd.read_csv(FRESH / f"{event}_labels.csv", index_col="rid").loc[extracted.source_rid]
            np.testing.assert_array_equal(expected[SOURCE_COORDINATES], extracted[SOURCE_COORDINATES])
        verified.append(dict(event=event, added_rows=len(chosen), nearest_prior_cohort_km=nearest_prior,
                             nearest_sylhet_test_km=nearest_sylhet))
    pd.DataFrame(verified).to_csv(RESULTS / "addition_spatial_audit.csv", index=False)


def check_india_cutoffs():
    for size in SIZES:
        if size == 150_000:
            spec = json.loads((PRIOR / "india_model_lock.json").read_text())["models"]["add"]
            pred = pd.read_csv(PRIOR / "india_holdout_predictions.csv.gz", float_precision="round_trip")
            pred = pred.loc[pred.model_key.eq("add")]
        else:
            spec = json.loads((RESULTS / f"india_lock_{size}.json").read_text())
            pred = pd.read_csv(RESULTS / f"india_predictions_{size}.csv.gz", float_precision="round_trip")
        folds = list(pred.groupby("region"))
        assert {region: len(part) for region, part in folds} == {"Assam": 16_000, "Bihar": 8_000, "Kerala": 8_000}
        result = np.array([np.mean([f1_score(part.flood, part.score.gt(cutoff)) for _, part in folds])
                           for cutoff in CUTOFFS])
        best = np.flatnonzero(np.isclose(result, result.max(), rtol=0, atol=1e-12))[-1]
        assert spec["cutoff"] == CUTOFFS[best] and digest(WORK / spec["model_path"]) == spec["model_sha256"]


def check_external_metrics():
    scores = pd.read_csv(RESULTS / "external_scores.csv")
    assert len(scores) == 24 and not scores.duplicated(["site", "training_rows", "policy"]).any()
    for site in PLACES:
        pred = pd.read_csv(RESULTS / f"{site}_predictions.csv.gz", float_precision="round_trip")
        assert pred.rid.is_unique
        for row in scores.loc[scores.site.eq(site)].itertuples():
            score = pred[f"score_{row.training_rows}"]
            y = pred.flood
            decisions = score.gt(row.cutoff)
            if row.policy == "india_locked":
                np.testing.assert_array_equal(pred[f"flood_{row.training_rows}"], decisions)
            tn, fp, fn, tp = confusion_matrix(y, decisions, labels=[0, 1]).ravel()
            assert (row.n, row.actual_flood, row.caught_flood, row.missed_flood, row.false_alarms,
                    row.true_negatives) == (len(y), int(y.sum()), tp, fn, fp, tn)
            np.testing.assert_allclose([row.accuracy, row.balanced_accuracy, row.roc_auc, row.f1],
                                       [accuracy_score(y, decisions), balanced_accuracy_score(y, decisions),
                                        roc_auc_score(y, score), f1_score(y, decisions)], rtol=0, atol=1e-12)
    table = (scores.loc[scores.policy.eq("india_locked")]
             .pivot(index="site", columns="training_rows", values="accuracy").reindex(PLACES))
    print((100 * table).round(3).to_string())
    print("Verified 50,000 additional Indian cells, three India-only cutoffs, and all 24 external score rows.")


if __name__ == "__main__":
    check_additions()
    check_india_cutoffs()
    check_external_metrics()
