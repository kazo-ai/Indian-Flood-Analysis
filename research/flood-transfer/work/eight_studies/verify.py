from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
METRICS = ["accuracy", "roc_auc", "f1_flood"]


def result(y, p, predictions=None):
    y = np.asarray(y, dtype=bool)
    p = np.round(np.asarray(p), 13)
    pred = p > 0.5 if predictions is None else np.asarray(predictions, dtype=bool)
    tp = (pred & y).sum()
    fp = (pred & ~y).sum()
    fn = (~pred & y).sum()
    tn = (~pred & ~y).sum()
    positives = tp + fn
    negatives = tn + fp
    auc = (rankdata(p)[y].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    return dict(accuracy=(tp + tn)/len(y), roc_auc=auc, f1_flood=2*tp/(2*tp + fp + fn),
                n=len(y), tp=tp, fp=fp, fn=fn, tn=tn)


def verify(tag):
    folds = pd.read_csv(ROOT / f"{tag}_scores.csv")
    pred = pd.read_csv(ROOT / f"{tag}_predictions.csv.gz")
    for (name, fold), g in pred.groupby(["test", "fold"]):
        expected = folds[(folds.test == name) & (folds.fold == fold)].iloc[0]
        m = result(g.y, g.p, g.p > 0.5)
        assert expected.n_test == m["n"]
        # Use midranks after rounding serialized probabilities to common precision.
        dif = max(abs(expected[k] - m[k]) for k in METRICS)
        assert dif < 0.0002, (tag, name, fold, dif)
    pooled = []
    for name, g in pred.groupby("test"):
        assert not g.row.duplicated().any()
        pooled.append(dict(test=name, **result(g.y, g.p, g.p > 0.5)))
    print(f"{tag}: verified {len(pred):,} prediction rows", flush=True)
    return pooled


if __name__ == "__main__":
    rows = [r for tag in ["laos", "yeoju"] for r in verify(tag)]
    priors = pd.read_csv(ROOT.parent / "yangon_transfer/yangon_predictions.csv", keep_default_na=False)
    for name, g in priors.groupby("evaluation"):
        rows.append(dict(test=name, **result(g.flood_label, g.flood_score, g.flood_prediction)))
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "pooled_audit.csv", index=False)
    print(r.round(5).to_string(index=False))
