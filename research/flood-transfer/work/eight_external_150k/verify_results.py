"""Audit each prediction table and combine it with the four fixed earlier tests."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.neighbors import BallTree

from run_external import PLACES, PRIOR, RESULTS, SOURCE, WORK, digest, get_receipt
from sample_rivers import ROSTERS


def verify_scores(record, predictions, truth, score):
    y, p = predictions[truth], predictions[score]
    call = p.gt(.24)
    tn, fp, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
    assert len(y) == record.n and int(y.sum()) == record.actual_flood
    assert (tp, fn, fp, tn) == (record.caught_flood, record.missed_flood, record.false_alarms, record.true_negatives)
    np.testing.assert_allclose([record.accuracy, record.roc_auc, record.f1, record.balanced_accuracy],
                               [accuracy_score(y, call), roc_auc_score(y, p), f1_score(y, call),
                                balanced_accuracy_score(y, call)], rtol=0, atol=1e-12)


def verify_reference(info, site):
    for prefix in ("source", "dry_source", "grid"):
        key = f"{prefix}_file"
        if key in info:
            assert digest(SOURCE / info[key]) == info[f"{prefix}_sha256"], site


def main():
    new = pd.read_csv(RESULTS / "scores.csv")
    assert tuple(new.site) == PLACES and new.cutoff.eq(.24).all()
    base = pd.read_csv(WORK / "india_17_learning_curve/results/external_scores.csv")
    earlier = base.loc[base.policy.eq("india_locked") & base.training_rows.eq(150_000)].copy()
    assert len(earlier) == 4 and earlier.cutoff.eq(.24).all()
    indian_coordinates = pd.concat([pd.read_csv(WORK / file, usecols=["lon", "lat"]) for file in ROSTERS],
                                   ignore_index=True)
    assert len(indian_coordinates) == 150_000
    tree = BallTree(np.deg2rad(indian_coordinates[["lat", "lon"]].to_numpy()), metric="haversine")
    separation = {}
    for row in new.itertuples(index=False):
        source, info = get_receipt(row.site)
        verify_reference(info, row.site)
        pred = pd.read_csv(RESULTS / f"{row.site}_predictions.csv", index_col="rid", float_precision="round_trip")
        pd.testing.assert_frame_equal(source, pred[source.columns])
        assert source.flood.value_counts().to_dict() == {0: info["non_flood"], 1: info["flood"]}
        assert pred.predicted.eq(pred.score.gt(.24)).all()
        verify_scores(row, pred, "flood", "score")
        nearest = tree.query(np.deg2rad(pred[["lat", "lon"]].to_numpy()))[0].min() * 6371.0088
        assert nearest > 100, (row.site, nearest)
        separation[row.site] = float(nearest)

    for row in earlier.itertuples(index=False):
        pred = pd.read_csv(PRIOR / f"{row.site}_predictions.csv.gz", float_precision="round_trip")
        verify_scores(row, pred, "flood", "add_score")

    previous_refs = {
        "laos": "Nam Ngum basin study roster", "yangon": "Yangon Table S1 roster",
        "yeoju": "Yeoju study grid roster", "sylhet": "Sylhet 2022 study archive roster",
    }
    earlier["reference"] = earlier.site.map(previous_refs)
    earlier["predictor_families"] = 17
    new["nearest_india_training_km"] = new.site.map(separation)
    all_rows = pd.concat([earlier.drop(columns="policy"), new], ignore_index=True)
    columns = ["site", "reference", "observed", "label_source", "n", "accuracy", "roc_auc", "f1",
               "balanced_accuracy", "actual_flood", "caught_flood", "missed_flood", "false_alarms", "true_negatives",
               "cutoff", "training_rows", "predictor_families", "nearest_india_training_km", "notes"]
    all_rows[columns].to_csv(RESULTS / "all_12_sites.csv", index=False)
    print(all_rows[["site", "n", "accuracy", "roc_auc", "f1", "caught_flood", "actual_flood", "false_alarms"]].to_string(index=False))
    print(f"Verified all {len(all_rows)} site metrics and labels from point-level files.", flush=True)


if __name__ == "__main__":
    main()
