"""Independently check the Sylhet metrics and paired accuracy difference."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

root = Path(__file__).resolve().parent / "results"
rows = pd.read_csv(root / "scores.csv")
pred = pd.read_csv(root / "predictions.csv", float_precision="round_trip")
assert len(pred) == 20_000 and pred.flood.sum() == 10_000
assert pred.point_id.is_unique and list(rows.model) == ["full_15", "without_local_relief_14"]
correct = {}
for row in rows.itertuples():
    y = pred.flood
    p = pred[row.model]
    called = p > row.cutoff
    assert np.array_equal(called, pred[f"{row.model}_flood_call"])
    assert (called & y.eq(1)).sum() == row.caught_flood
    assert (called & y.eq(0)).sum() == row.false_alarms
    assert np.isclose(accuracy_score(y, called), row.accuracy)
    assert np.isclose(roc_auc_score(y, p), row.roc_auc)
    assert np.isclose(f1_score(y, called), row.f1)
    correct[row.model] = called == y

only_full = correct["full_15"] & ~correct["without_local_relief_14"]
only_reduced = correct["without_local_relief_14"] & ~correct["full_15"]
d = only_full.astype(int) - only_reduced.astype(int)
summary = pd.DataFrame({"d": d, "block": pred.block}).groupby("block").d.agg(["sum", "count"])
indices = np.random.default_rng(42).integers(len(summary), size=(10_000, len(summary)))
draws = summary["sum"].to_numpy()[indices].sum(axis=1) / summary["count"].to_numpy()[indices].sum(axis=1)
paired = {"accuracy_delta_full_minus_reduced": float(d.mean()), "full_only_correct": int(only_full.sum()),
          "reduced_only_correct": int(only_reduced.sum()), "blocks": len(summary),
          "paired_block_bootstrap_interval_95": np.quantile(draws, [.025,.975]).tolist()}
(root / "paired_accuracy.json").write_text(json.dumps(paired, indent=2) + "\n")
print("Verified both models' metrics against the 20,000 prediction records.")
print(paired)
