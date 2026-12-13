"""Fit and compare the same 17 predictors at 100k, 150k, and 200k India rows."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
RESULTS = HERE / "results"
DATA = HERE / "data"
PRIOR = WORK / "river_predictor_trial/results"
sys.path.insert(0, str(PRIOR.parent))
from run_trial import CUTOFFS, FEATURES, PLACES, all_thresholds, estimator, load_150k, metrics, sample_file
from sample_rivers import coordinate_digest, digest

COLUMNS = FEATURES["add"]
SIZES = (100_000, 150_000, 200_000)


def base_training_data():
    x, labels, inputs, _, _ = load_150k(write_roster=False)
    new, points, files = sample_file("india")
    assert len(x) == 150_000 and x.index.equals(new.index) and labels.index.equals(x.index)
    np.testing.assert_allclose(labels[["lon", "lat"]], points, rtol=0, atol=1e-12)
    return x.join(new)[COLUMNS], labels, inputs + files


def data_for(size):
    x, labels, inputs = base_training_data()
    if size == 100_000:
        return x.iloc[:size], labels.iloc[:size], inputs
    point_path = DATA / "india_added_locations.csv"
    base_path = DATA / "india_added_base.csv"
    plan_path = DATA / "addition_plan.csv"
    point = pd.read_csv(point_path, index_col="rid", float_precision="round_trip")
    feature = pd.read_csv(base_path, index_col="rid", float_precision="round_trip")
    neighbors, _, files = sample_file("india_extra", directory=HERE / "neighborhood", locations=point)
    assert len(point) == 50_000 and point.index.equals(feature.index) and point.index.equals(neighbors.index)
    together = pd.concat([labels, point[labels.columns]], ignore_index=True)
    combined = pd.concat([x, feature.join(neighbors)[COLUMNS]], ignore_index=True)
    assert len(together) == size and len(combined) == size
    return combined, together, inputs + [point_path, base_path, plan_path, *files]


def fit_model(size):
    x, labels, inputs = data_for(size)
    prior_lock = WORK / "india_events_150k/results/india_model_lock.json"
    prior = json.loads(prior_lock.read_text())
    regions = prior["selection_regions"]
    exclusions = prior["additional_regions_excluded_from_fitting_each_holdout"]
    assert len(labels) == size and list(x.columns) == COLUMNS
    y = labels.flooded.to_numpy()
    predictions, fold_scores = [], []
    for region in regions:
        test = labels.region.eq(region).to_numpy()
        fit = ~test & ~labels.region.isin(exclusions[region]).to_numpy()
        assert test.sum() == (16_000 if region == "Assam" else 8_000)
        model = estimator(15, leaf=1, columns=COLUMNS).fit(x.loc[fit], y[fit])
        p = model.predict_proba(x.loc[test])[:, 1]
        del model
        predictions.append(pd.DataFrame(dict(rid=np.flatnonzero(test), region=region, flood=y[test], score=p)))
        fold_scores.append((region, y[test], p, int(fit.sum())))
        print(f"{size:,}: scored {region} holdout", flush=True)
    mean_f1 = np.mean([all_thresholds(target, p) for _, target, p, _ in fold_scores], axis=0)
    best = np.flatnonzero(np.isclose(mean_f1, mean_f1.max(), rtol=0, atol=1e-12))[-1]
    cutoff = float(CUTOFFS[best])
    path = RESULTS / f"extra_trees_{size}.joblib"
    temp = path.with_suffix(".tmp")
    full = estimator(15, leaf=1, columns=COLUMNS).fit(x, y)
    joblib.dump(full, temp, compress=3)
    del full
    temp.replace(path)
    records = [dict(region=region, training_rows=n, cutoff=cutoff, **metrics(target, p, cutoff))
               for region, target, p, n in fold_scores]
    pd.DataFrame(records).to_csv(RESULTS / f"india_scores_{size}.csv", index=False)
    pd.DataFrame(dict(cutoff=CUTOFFS, mean_region_f1=mean_f1)).to_csv(RESULTS / f"india_cutoff_{size}.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(RESULTS / f"india_predictions_{size}.csv.gz", index=False)
    receipt = dict(rows=size, columns=COLUMNS, cutoff=cutoff, mean_india_f1=float(mean_f1[best]),
                   mean_india_auc=float(np.mean([row["roc_auc"] for row in records])), selection_regions=regions,
                   exclusions=exclusions, model_path=path.relative_to(WORK).as_posix(), model_sha256=digest(path),
                   inputs={path.relative_to(WORK).as_posix(): digest(path) for path in inputs + [prior_lock]})
    (RESULTS / f"india_lock_{size}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{size:,} locked at {cutoff:.2f}, India mean ROC-AUC {receipt['mean_india_auc']:.4f}.", flush=True)


def score_models():
    sys.path.insert(0, str(WORK))
    from h2_external.run import external_data

    models = {size: json.loads((RESULTS / f"india_lock_{size}.json").read_text()) for size in (100_000, 200_000)}
    prior = json.loads((PRIOR / "india_model_lock.json").read_text())
    models[150_000] = prior["models"]["add"]
    common_cutoff = models[150_000]["cutoff"]
    audits, tables, cases = [], {}, {}
    for size, spec in models.items():
        assert spec["columns"] == COLUMNS
        assert spec.get("rows", spec.get("training_rows")) == size
        assert all(digest(WORK / path) == expected for path, expected in spec.get("inputs", {}).items())
    for site in PLACES:
        x, y = external_data(site)
        extra, _, _ = sample_file(site)
        assert x.index.equals(extra.index)
        cases[site] = (x.join(extra)[COLUMNS], y)
        tables[site] = pd.DataFrame(dict(rid=x.index, flood=y))
    for size in SIZES:
        spec = models[size]
        path = WORK / spec["model_path"]
        assert digest(path) == spec["model_sha256"]
        fitted = joblib.load(path)
        for site, (x, y) in cases.items():
            p = fitted.predict_proba(x)[:, 1]
            table = tables[site]
            if size == 150_000:
                reference = pd.read_csv(PRIOR / f"{site}_predictions.csv.gz", float_precision="round_trip")
                np.testing.assert_array_equal(reference.rid, table.rid)
                np.testing.assert_array_equal(reference.flood, y)
                np.testing.assert_allclose(reference.add_score, p, rtol=0, atol=1e-12)
            table[f"score_{size}"] = p
            table[f"flood_{size}"] = (p > spec["cutoff"]).astype(int)
            for policy, cutoff in (("india_locked", spec["cutoff"]), ("common_150k", common_cutoff)):
                audits.append(dict(site=site, training_rows=size, policy=policy, cutoff=cutoff, **metrics(y, p, cutoff)))
        del fitted
        print(f"{size:,}: scored all four fixed external sites", flush=True)
    for site, table in tables.items():
        table.to_csv(RESULTS / f"{site}_predictions.csv.gz", index=False)
    pd.DataFrame(audits).to_csv(RESULTS / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["100k", "200k", "score"])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "score":
        score_models()
    else:
        fit_model({"100k": 100_000, "200k": 200_000}[args.stage])
