"""Recalculate folds and summary metrics from the saved predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

root = Path(__file__).resolve().parent / "results"
predictions = pd.read_csv(root / "holdout_predictions.csv.gz", float_precision="round_trip")
metrics = pd.read_csv(root / "event_scores.csv")
summary = pd.read_csv(root / "five_model_summary.csv")
tuning = pd.read_csv(root / "inner_selection.csv")
assert len(metrics) == 40 and len(summary) == 10 and len(tuning) == 20
for model, group in predictions.groupby("model"):
    assert np.array_equal(np.sort(group.row), np.arange(32_000))
    for event, rows in group.groupby("event"):
        assert len(rows) == 8000 and rows.flood.sum() == 4000
        y = rows.flood.to_numpy()
        p = rows.score.to_numpy()
        tuned = tuning[(tuning.model == model) & (tuning.event == event)].iloc[0]
        expected_setting = tuned.first_value if tuned.first_inner_auc >= tuned.second_inner_auc else tuned.second_value
        assert tuned.chosen_value == expected_setting
        assert np.allclose(rows.inner_tuned_cutoff, tuned.cutoff)
        for policy, cutoff in [("fixed_0.50", .5), ("inner_tuned", tuned.cutoff)]:
            result = metrics[(metrics.model == model) & (metrics.event == event)
                             & (metrics.threshold_policy == policy)].iloc[0]
            called = p > cutoff
            assert np.isclose(result.accuracy, accuracy_score(y, called))
            assert np.isclose(result.roc_auc, roc_auc_score(y, p))
            assert np.isclose(result.f1, f1_score(y, called))
            assert result.caught_flood == ((y == 1) & called).sum()
            assert result.false_alarms == ((y == 0) & called).sum()
for row in summary.itertuples():
    split = metrics[(metrics.model == row.model) & (metrics.threshold_policy == row.threshold_policy)]
    assert np.allclose([row.mean_accuracy, row.mean_roc_auc, row.mean_f1],
                       split[["accuracy", "roc_auc", "f1"]].mean())
    assert row.floods_caught == split.caught_flood.sum() and row.false_alarms == split.false_alarms.sum()
    assert row.floods_total == row.non_flood_total == 16_000
print("Verified 160,000 held-out scores, 40 fold records and 10 summary rows.")
