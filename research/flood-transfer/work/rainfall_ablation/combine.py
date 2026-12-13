"""Verify paired predictions and summarize regional Extra Trees results."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from run import INDIA, REGIONS, VARIANTS

RESULTS = Path(__file__).resolve().parent / "results"


def combine(results=RESULTS, variants=VARIANTS):
    source = pd.read_csv(INDIA, usecols=["event", "flooded"])
    all_folds = []
    for key, model in variants.items():
        rows = pd.read_csv(results / f"{key}_fold_scores.csv")
        predictions = pd.read_csv(results / f"{key}_holdout_predictions.csv.gz", float_precision="round_trip")
        thresholds = pd.read_csv(results / f"{key}_threshold_search.csv")
        assert len(rows) == 6 and len(predictions) == len(source) == 32_000
        assert np.array_equal(predictions.rid, source.index)
        assert np.array_equal(predictions.flood, source.flooded)
        assert np.array_equal(predictions.event, source.event)
        assert np.array_equal(predictions.region, source.event.map(REGIONS))
        assert not rows.duplicated(["region", "cutoff_policy"]).any()
        assert rows.variant.eq(model).all()

        for region, points in predictions.groupby("region"):
            assert len(points) == (16_000 if region == "Assam" else 8_000)
            assert points.flood.sum() == len(points) // 2
            grid = thresholds.loc[thresholds.held_out_region.eq(region)]
            assert len(grid) == 91
            tied = np.isclose(grid.mean_inner_f1, grid.mean_inner_f1.max(), rtol=0, atol=1e-12)
            chosen = grid.loc[tied, "cutoff"].max()
            assert points.tuned_cutoff.eq(chosen).all()
            for row in rows.loc[rows.region.eq(region)].itertuples():
                assert row.n == len(points) and row.training_points == len(source) - len(points)
                assert row.cutoff == (chosen if row.cutoff_policy == "inner_tuned" else 0.50)
                y, p = points.flood, points.score
                assert np.isfinite(p).all() and p.between(0, 1).all()
                decision = p > row.cutoff
                counts = confusion_matrix(y, decision, labels=[0, 1]).ravel().tolist()
                assert counts == [row.true_negatives, row.false_alarms, row.missed_flood, row.caught_flood]
                actual = [accuracy_score(y, decision), balanced_accuracy_score(y, decision),
                          roc_auc_score(y, p), f1_score(y, decision)]
                assert np.allclose(actual, [row.accuracy, row.balanced_accuracy, row.roc_auc, row.f1],
                                   rtol=0, atol=1e-13)
        all_folds.append(rows)

    scores = pd.concat(all_folds, ignore_index=True)
    scores.to_csv(results / "fold_comparison.csv", index=False)
    summary = (scores.groupby(["cutoff_policy", "variant"], sort=False)
               .agg(accuracy=("accuracy", "mean"), balanced_accuracy=("balanced_accuracy", "mean"),
                    roc_auc=("roc_auc", "mean"), f1=("f1", "mean"), caught_flood=("caught_flood", "sum"),
                    false_alarms=("false_alarms", "sum"), actual_flood=("actual_flood", "sum"), n=("n", "sum"))
               .reset_index())
    summary.to_csv(results / "three_region_summary.csv", index=False)
    print(scores.round(5).to_string(index=False))
    print(summary.round(5).to_string(index=False))
    print("Verified both cutoff policies from 64,000 held-out point predictions.")


if __name__ == "__main__":
    combine()
