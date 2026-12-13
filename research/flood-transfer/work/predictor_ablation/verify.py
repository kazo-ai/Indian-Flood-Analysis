"""Verify both the India-only selection and every external metric from saved scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

root = Path(__file__).resolve().parent / "results"
locked = root / "locked_ablation.json"
specification = json.loads(locked.read_text())
india = pd.read_csv(root / "india_holdout_predictions.csv.gz", float_precision="round_trip")
grid = specification["cutoff_choices"]
tuning = pd.read_csv(root / "india_tuning_scores.csv")
assert len(tuning) == 10
for name, fit in specification["ablations"].items():
    rows = tuning[tuning.removed == name]
    for row in rows.itertuples():
        p = f"without_{name}_leaf_{row.leaf}"
        maxima = []
        for t in grid:
            maxima.append(np.mean([
                f1_score(fold.flood, fold[p] > t) for _, fold in india.groupby("event")
            ]))
        assert np.isclose(max(maxima), row.f1)
        assert np.isclose(grid[np.flatnonzero(np.isclose(maxima, max(maxima), rtol=0, atol=1e-12))[-1]], row.cutoff)
    assert np.isclose(fit["mean"]["f1"], rows.f1.max())

external = pd.read_csv(root / "external_scores.csv")
assert len(external) == 21
for region, rows in external.groupby("region"):
    predictions = pd.read_csv(root / f"{region}_predictions.csv.gz", float_precision="round_trip")
    assert np.array_equal(predictions.rid.to_numpy(), np.arange(len(predictions)))
    y = predictions.flood.to_numpy()
    for row in rows.itertuples():
        if row.variant.startswith("without_"):
            fit = specification["ablations"][row.variant.removeprefix("without_")]
            assert row.cutoff == fit["cutoff"] and row.leaf == fit["min_samples_leaf"]
        p = predictions[row.variant].to_numpy()
        predicted = p > row.cutoff
        assert row.n == len(y)
        assert row.actual_flood == y.sum()
        assert row.caught_flood == ((y == 1) & predicted).sum()
        assert row.false_alarms == ((y == 0) & predicted).sum()
        assert np.isclose(accuracy_score(y, predicted), row.accuracy)
        assert np.isclose(roc_auc_score(y, p), row.roc_auc)
        assert np.isclose(f1_score(y, predicted), row.f1)
    print(f"Verified {len(rows)} results on {len(y):,} {region.title()} samples")
summary = pd.read_csv(root / "equal_region_summary.csv", index_col="variant")
recomputed = external.groupby("variant").accuracy.mean()
assert np.allclose(summary.mean_accuracy, recomputed.reindex(summary.index))
assert summary.mean_accuracy.is_monotonic_decreasing
print("India-only lock SHA-256", hashlib.sha256(locked.read_bytes()).hexdigest())
