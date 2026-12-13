"""Compare a fixed Extra Trees specification on the released Sylhet block folds."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = "Sylhet_flood_susceptibility_data_code/results/"
with ZipFile(HERE.parent / "new_country/data/sylhet_part1.zip") as archive:
    sample = pd.read_csv(io.BytesIO(archive.read(ROOT + "train_sample.csv")))
    prior = pd.read_csv(io.BytesIO(archive.read(ROOT + "cv_results.csv")))
    meta = json.loads(archive.read(ROOT + "model_summary.json"))

cols = ["elev", "hand", "slope", "curv", "twi", "sti", "dist", "dd", "rain", "lulc", "soil"]
x, y = sample[cols], sample.y.to_numpy()
assert not x.isna().any().any() and len(y) == 20000
count = meta["n_valid"]
flood_count = round(count * meta["flooded22_pct"] / 100)
rng = np.random.default_rng(42)
# Advance through the sample draws required by the published block assignment.
rng.choice(flood_count, 10_000, replace=False)
rng.choice(count - flood_count, 10_000, replace=False)
blocks = np.unique(sample.block)
permutation = dict(zip(blocks, rng.permutation(len(blocks))))
folds = list(GroupKFold(5).split(x, y, groups=sample.block.map(permutation)))
target = prior[prior.scheme.eq("block") & prior.model.eq("RF")].sort_values("fold")
assert [len(te) for _, te in folds] == target.n_test.tolist()
print("Recovered Sylhet author test sizes", target.n_test.tolist(), flush=True)
rows = []
models = {
    "RF rerun": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                                      n_jobs=6, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=1, max_features="sqrt",
                                       class_weight="balanced", n_jobs=6, random_state=42),
}
for k, (train, test) in enumerate(folds):
    assert not set(sample.block.iloc[train]) & set(sample.block.iloc[test])
    for key, model in models.items():
        p = model.fit(x.iloc[train], y[train]).predict_proba(x.iloc[test])[:, 1]
        hit = p >= .50
        row = dict(model=key, fold=k, n_test=len(test), acc=accuracy_score(y[test], hit),
                   auc=roc_auc_score(y[test], p), f1=f1_score(y[test], hit))
        rows.append(row)
        print(row, flush=True)
r = pd.DataFrame(rows)
r.to_csv(HERE / "sylhet_head_to_head.csv", index=False)
print(r.groupby("model")[["acc", "auc", "f1"]].mean())
print("Archive means")
print(prior[prior.scheme.eq("block")].groupby("model")[["acc", "auc", "f1"]].mean())
