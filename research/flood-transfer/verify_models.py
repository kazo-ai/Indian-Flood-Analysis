"""Reproduce the four-site A and E benchmark from the saved local artifacts."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent


def checked_file(record):
    path = ROOT / record["path"]
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != record["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def verify():
    manifest = json.loads((ROOT / "models.json").read_text())
    if sklearn.__version__ != manifest["versions"]["scikit-learn"]:
        raise RuntimeError("Install the scikit-learn version in requirements.txt.")
    reference = pd.read_csv(ROOT / manifest["reference_metrics"]).set_index(["site", "model"])
    data = {
        site: pd.read_csv(checked_file(record), float_precision="round_trip")
        for site, record in manifest["benchmark"].items()
    }
    for site, table in data.items():
        if len(table) != manifest["benchmark"][site]["rows"] or not table.rid.is_unique:
            raise ValueError(f"Row identity check failed for {site}")
    rows = []
    for name, record in manifest["models"].items():
        model = joblib.load(checked_file(record))
        columns = record["columns"]
        if list(model.feature_names_in_) != columns:
            raise ValueError(f"Feature order mismatch for Model {name}")
        for site, table in data.items():
            score = model.predict_proba(table[columns])[:, 1]
            actual = table.flood.to_numpy(dtype=bool)
            called = score > record["cutoff"]
            tp = int((actual & called).sum())
            fp = int((~actual & called).sum())
            fn = int((actual & ~called).sum())
            tn = int((~actual & ~called).sum())
            row = {
                "accuracy": (tn + tp) / len(table),
                "roc_auc": roc_auc_score(actual, score),
                "f1": 2 * tp / (2 * tp + fp + fn),
                "caught_flood": tp,
                "false_alarms": fp,
                "missed_flood": fn,
                "true_negatives": tn,
            }
            expected = reference.loc[(site, name), list(row)].to_numpy(float)
            np.testing.assert_allclose(list(row.values()), expected, rtol=0, atol=1e-12)
            rows.append({"site": site, "model": name, **row})
        del model
    results = pd.DataFrame(rows).pivot(index="site", columns="model", values="accuracy")
    print(results.to_string(float_format=lambda metric: f"{metric:.2%}"))
    print("All eight comparisons match the saved table.")


if __name__ == "__main__":
    verify()
