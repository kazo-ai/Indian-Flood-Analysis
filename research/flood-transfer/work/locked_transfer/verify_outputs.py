"""Check external metrics independently from the saved scores and predictions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

root = Path(__file__).resolve().parent / "results"
manifest = json.loads((root / "locked_selection.json").read_text())
reference = pd.read_csv(root / "external_scores.csv")
assert len(reference) == 6
assert set(reference.place) == {"laos", "yangon", "yeoju"}
assert set(reference.fit) == {"selected", "comparison"}
best = manifest["ranking"][0]
assert manifest["fit"]["selected"]["size"] == best["size"]
assert manifest["fit"]["selected"]["cutoff"] == best["cutoff"]
for record in reference.itertuples():
    frozen = manifest["fit"][record.fit]
    assert record.cutoff == frozen["cutoff"] and record.features == frozen["size"]
    file = root / f"{record.place}_predictions.csv.gz"
    data = pd.read_csv(file)
    assert np.array_equal(data.rid, np.arange(record.n))
    actual = data.flood.astype(bool)
    predicted = data[record.fit] > record.cutoff
    assert actual.sum() == record.actual_flood
    assert (predicted & actual).sum() == record.caught_flood
    assert (predicted & ~actual).sum() == record.false_alarms
    assert (np.isclose(accuracy_score(actual, predicted), record.accuracy)
            and np.isclose(roc_auc_score(actual, data[record.fit]), record.roc_auc)
            and np.isclose(f1_score(actual, predicted), record.f1))
    print(f"{record.place:7} {record.fit:11} {record.n:7,d} {record.accuracy:.5f} "
          f"{record.roc_auc:.5f} {record.f1:.5f} {record.caught_flood:,}/{record.actual_flood:,}")
print("Lock SHA-256", hashlib.sha256((root / "locked_selection.json").read_bytes()).hexdigest())
