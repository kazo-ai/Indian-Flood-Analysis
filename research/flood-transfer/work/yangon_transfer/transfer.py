"""India-to-Yangon transfer of the M21 Extra Trees configuration."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

def m21():
    # Match train_final_m21.py and models.py at repository commit 6741012.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=1,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
    )

def score(x_train, y_train, x_test, y_test):
    model = m21().fit(x_train, y_train)
    predicted = model.predict(x_test)
    flood_scores = model.predict_proba(x_test)[:, 1]
    metrics = (
        len(y_train), len(y_test), int(y_test.sum()), int(predicted.sum()),
        accuracy_score(y_test, predicted), roc_auc_score(y_test, flood_scores),
        f1_score(y_test, predicted, pos_label=1, zero_division=0),
    )
    return metrics, predicted, flood_scores

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("india_csv", type=Path)
    parser.add_argument("yangon_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    india = read_rows(args.india_csv)
    yangon = read_rows(args.yangon_csv)
    india_x = np.array([[float(r["elevation"]), float(r["slope"])] for r in india])
    india_y = np.array([int(r["flooded"]) for r in india])
    india_events = np.array([r["event"] for r in india])
    yangon_percent = np.array([float(r["slope_percent"]) for r in yangon])
    yangon_x = np.column_stack((
        [float(r["elevation_m"]) for r in yangon],
        np.degrees(np.arctan(yangon_percent / 100)),
    ))
    label_to_int = {"Flood": 1, "Non-Flood": 0}
    yangon_y = np.array([label_to_int[r["flood_condition"]] for r in yangon])
    yangon_fold = np.array([int(r["test_fold_seed_42"]) for r in yangon])

    assert np.isfinite(india_x).all() and np.isfinite(yangon_x).all()
    assert Counter(india_y) == {0: 16000, 1: 16000}
    assert Counter(yangon_y) == {0: 67, 1: 183}
    assert Counter(yangon_fold) == {fold: 50 for fold in range(1, 6)}
    assert [int(r["id"]) for r in yangon] == list(range(1, 251))

    # Fit the primary model on India.
    transfer_result, transfer_pred, transfer_score = score(india_x, india_y, yangon_x, yangon_y)
    results = [("India to Yangon", "All Yangon rows", *transfer_result)]
    predictions = [
        (r["id"], "India to Yangon", r["test_fold_seed_42"], e, s, y, p, prob)
        for r, (e, s), y, p, prob in zip(yangon, yangon_x, yangon_y, transfer_pred, transfer_score)
    ]

    # Fit a Yangon control with the same predictors.
    for fold in range(1, 6):
        test = yangon_fold == fold
        train = ~test
        fold_result, pred, probs = score(yangon_x[train], yangon_y[train], yangon_x[test], yangon_y[test])
        results.append(("Yangon local CV", str(fold), *fold_result))
        ids = [r["id"] for r, used in zip(yangon, test) if used]
        predictions.extend(
            (sample_id, "Yangon local CV", fold, e, s, y, p, prob)
            for sample_id, (e, s), y, p, prob in zip(ids, yangon_x[test], yangon_y[test], pred, probs)
        )

    # Use the same two predictors for the India folds.
    for train, test in LeaveOneGroupOut().split(india_x, india_y, india_events):
        event_result, _, _ = score(india_x[train], india_y[train], india_x[test], india_y[test])
        results.append(("India event CV", india_events[test][0], *event_result))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "transfer_scores.csv",
               ["evaluation", "test_group", "train_rows", "test_rows", "test_flood_rows",
                "predicted_flood_rows", "accuracy", "roc_auc", "f1_flood"], results)
    write_rows(args.output_dir / "yangon_predictions.csv",
               ["id", "evaluation", "yangon_fold", "elevation_m", "slope_degrees",
                "flood_label", "flood_prediction", "flood_score"], predictions)
    for evaluation in ("India to Yangon", "Yangon local CV", "India event CV"):
        rows = [r for r in results if r[0] == evaluation]
        print(evaluation, np.mean([r[-3:] for r in rows], axis=0))
        for row in rows:
            print(" ", row)
    print("Source and target bounds:", india_x.min(axis=0), india_x.max(axis=0),
          yangon_x.min(axis=0), yangon_x.max(axis=0))
    print("Yangon points beyond the Indian training slope maximum:",
          int((yangon_x[:, 1] > india_x[:, 1].max()).sum()))
    print("scikit-learn", sklearn.__version__)
    for path in (args.india_csv, args.yangon_csv):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
