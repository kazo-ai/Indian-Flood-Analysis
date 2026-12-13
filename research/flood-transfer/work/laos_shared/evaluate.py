"""Paired India-to-Laos Extra Trees experiments on a fixed test sample."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn import __version__
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
EARLIER = WORK / "eight_studies"
TERRAIN = ["elevation", "slope"]
PHYSICAL = TERRAIN + ["aspect_east", "aspect_north", "curvature", "twi", "spi", "distance_to_river"]
ALL = PHYSICAL + ["ndvi", "land_cover", "rainfall", "soil_texture"]
CATEGORICAL = ["land_cover", "soil_texture"]


def add_aspect(frame):
    # An east-facing slope is +1 on the east component. Flat cells have no aspect.
    angle = np.deg2rad(frame["aspect"])
    frame["aspect_east"] = np.sin(angle).where(frame["slope"] > 0, 0.0).where(frame["aspect"].notna())
    frame["aspect_north"] = np.cos(angle).where(frame["slope"] > 0, 0.0).where(frame["aspect"].notna())


def make_model(columns):
    categories = [c for c in CATEGORICAL if c in columns]
    quantities = [c for c in columns if c not in categories]
    encoder = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), quantities),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value=-1),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categories),
    ])
    model = ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                                 class_weight="balanced", random_state=42, n_jobs=6)
    return make_pipeline(encoder, model)


def scores(name, row_count, y, p):
    pos = y == 1
    pred = p > 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, p)
    pairwise = (rankdata(p)[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
    assert np.isclose(auc, pairwise, atol=1e-14)
    return dict(experiment=name, train_count=row_count, test_count=len(y),
                accuracy=(tn + tp)/len(y), roc_auc=auc, f1=2*tp/(2*tp+fp+fn),
                recall=tp/(tp+fn), tn=tn, fp=fp, fn=fn, tp=tp)


def validate_grid(x, y):
    assert x.index.is_unique and np.array_equal(x.index, np.arange(len(y)))
    assert (x["elevation"].between(-500, 9000) | x["elevation"].isna()).all()
    assert (x["slope"].between(0, 90) | x["slope"].isna()).all()
    assert (x["aspect"].between(0, 360) | x["aspect"].isna()).all()
    assert (x["ndvi"].between(-1, 1) | x["ndvi"].isna()).all()
    assert (x["land_cover"].between(1, 17) | x["land_cover"].isna()).all()
    assert (x["soil_texture"].between(1, 12) | x["soil_texture"].isna()).all()
    assert (x["rainfall"].between(0, 15000) | x["rainfall"].isna()).all()
    assert (x["distance_to_river"].between(0, 5_000.01) | x["distance_to_river"].isna()).all()
    assert np.isfinite(x.fillna(0).to_numpy()).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--india", type=Path, default=WORK / "repo/data/processed/flood_dataset.csv")
    parser.add_argument("--laos", type=Path, default=EARLIER / "laos_analysis_rows.csv")
    parser.add_argument("--earlier", type=Path, default=EARLIER / "laos_predictions.csv.gz")
    parser.add_argument("--samples", type=Path, default=HERE / "sampled")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    assert __version__ == "1.8.0", __version__
    args.out.mkdir(exist_ok=True, parents=True)
    india = pd.read_csv(args.india, usecols=["event", "flooded", *TERRAIN])
    laos = pd.read_csv(args.laos, usecols=["flood", "elevation_reconstructed", "slope_reconstructed"])
    yi, yt = india.flooded.to_numpy(), laos.flood.to_numpy()
    assert np.array_equal(np.bincount(yi), [16_000, 16_000])
    assert np.array_equal(np.bincount(yt), [194, 194])
    xi, xt = (pd.read_csv(args.samples / f"{place}.csv", index_col="rid") for place in ("india", "laos"))
    for frame, y in [(xi, yi), (xt, yt)]:
        frame["distance_to_river"] = frame["distance_to_river"].clip(upper=5_000)
        validate_grid(frame, y)
        add_aspect(frame)

    records, event_scores = [], []
    predictions = pd.DataFrame({"rid": xt.index, "flood": yt})
    old = pd.read_csv(args.earlier)
    old = old[old.test == "India to Laos"].sort_values("row")
    assert np.array_equal(old.row, xt.index) and np.array_equal(old.y, yt)
    old_x = india[TERRAIN]
    old_xt = laos[["elevation_reconstructed", "slope_reconstructed"]].set_axis(TERRAIN, axis=1)
    old_p = make_model(TERRAIN).fit(old_x, yi).predict_proba(old_xt)[:, 1]
    assert np.allclose(old_p, old.p.to_numpy(), atol=1e-12)
    predictions["prior_2"] = old.p.to_numpy()
    records.append(scores("prior_2", len(yi), yt, predictions["prior_2"].to_numpy()))

    for label, columns in [("shared_2", TERRAIN), ("shared_7", PHYSICAL), ("shared_11", ALL)]:
        model = make_model(columns).fit(xi[columns], yi)
        probabilities = model.predict_proba(xt[columns])[:, 1]
        assert np.array_equal(model.predict(xt[columns]), probabilities > .5)
        predictions[label] = probabilities
        result = scores(label, len(yi), yt, probabilities)
        records.append(result)
        print(result, flush=True)
        for train, test in LeaveOneGroupOut().split(xi, yi, india.event):
            fit = make_model(columns).fit(xi.iloc[train][columns], yi[train])
            p = fit.predict_proba(xi.iloc[test][columns])[:, 1]
            row = scores(label, len(train), yi[test], p)
            event_scores.append(dict(event=india.event.iloc[test[0]], **row))

    pd.DataFrame(records).to_csv(args.out / "laos_transfer_comparison.csv", index=False)
    pd.DataFrame(event_scores).to_csv(args.out / "india_event_controls.csv", index=False)
    predictions.to_csv(args.out / "laos_transfer_predictions.csv", index=False)
    for region, frame in [("India", xi), ("Laos", xt)]:
        print(f"{region} missing: {frame.isna().sum().to_dict()}", flush=True)
        print(frame.quantile([0, .1, .5, .9, 1]).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
