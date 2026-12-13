"""Lock two fits on India, then compare them on four external samples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = WORK / "locked_transfer/sampled"
REGION_COUNTS = {"laos": (194, 194), "yangon": (67, 183),
                 "yeoju": (154077, 154077), "sylhet": (10000, 10000)}
H2 = "H2 soft voting"
EXTRA = "Extra Trees"
NAMES = {H2: "h2", EXTRA: "extra_trees"}

sys.path.insert(0, str(WORK / "five_model_india"))
import benchmark as five
from benchmark_locked import all_thresholds, digest, estimator, labels_for, load_features, summarize
from extract_common import ALL
from evaluate import add_aspect


def lock_india(out):
    features = load_features("india", SAMPLES)[five.FEATURES]
    source = pd.read_csv(five.DEFAULT_INDIA, usecols=["event", "flooded"])
    assert features.index.equals(source.index)
    assert source.groupby(["event", "flooded"]).size().tolist() == [4000] * 8
    labels = source.flooded.to_numpy()
    candidates = {name: five.CANDIDATES[name] for name in NAMES}
    fold_choices = {**candidates, "Random Forest": (2,), "XGBoost": (6,)}
    folds = {}
    for event in sorted(source.event.unique()):
        hold = source.event.eq(event).to_numpy()
        fitted = five.predict_candidates(features.loc[~hold], labels[~hold],
                                         features.loc[hold], fold_choices)
        folds[event] = (np.flatnonzero(hold), fitted)
        print(f"Scored India validation event {event} for both model candidates.", flush=True)

    evidence = WORK / "five_model_india/results"
    prior_rows = pd.read_csv(evidence / "inner_selection.csv", dtype={"chosen_value": str})
    prior_scores = pd.read_csv(evidence / "holdout_predictions.csv.gz", float_precision="round_trip")
    candidate_rows, grid_rows, fold_rows, prediction_rows = [], [], [], []
    models = {}
    for name, choices in candidates.items():
        by_fit = {}
        for setting in choices:
            by_fit[setting] = [roc_auc_score(labels[ix], scores[name][setting])
                               for ix, scores in folds.values()]
            candidate_rows.append(dict(model=name, setting=setting, **dict(zip(folds, by_fit[setting])),
                                       mean_roc_auc=float(np.mean(by_fit[setting]))))
        winner = max(choices, key=lambda setting: np.mean(by_fit[setting]))
        means = np.mean([all_thresholds(labels[ix], scores[name][winner])
                         for ix, scores in folds.values()], axis=0)
        best_index = np.flatnonzero(np.isclose(means, means.max(), rtol=0, atol=1e-12))[-1]
        cutoff = float(five.CUTOFFS[best_index])
        grid_rows.extend(dict(model=name, cutoff=float(value), mean_flood_f1=float(f1))
                         for value, f1 in zip(five.CUTOFFS, means))

        for event, (ix, scores) in folds.items():
            prior_setting = prior_rows.loc[prior_rows.model.eq(name) & prior_rows.event.eq(event),
                                           "chosen_value"].item()
            matched = next(setting for setting in choices if str(setting) == prior_setting)
            prior = prior_scores.loc[prior_scores.model.eq(name) & prior_scores.event.eq(event)].sort_values("row")
            assert np.array_equal(prior.row, ix) and np.array_equal(prior.flood, labels[ix])
            np.testing.assert_allclose(scores[name][matched], prior.score, rtol=0, atol=1e-12)
            p = scores[name][winner]
            fold_rows.append(dict(model=name, event=event, cutoff=cutoff, **summarize(labels[ix], p, cutoff)))
            prediction_rows.append(pd.DataFrame(dict(model=name, event=event, row=ix, flood=labels[ix], score=p)))

        models[name] = dict(setting=winner, cutoff=cutoff, india_mean_roc_auc=float(np.mean(by_fit[winner])),
                            india_mean_flood_f1=float(means[best_index]))
        print(f"Selected on India: {name}, setting {winner}, cutoff {cutoff:.2f}.", flush=True)

    # Reuse the India encoder and H2 scaling settings.
    sys.path.insert(0, str(WORK / "repo"))
    from models import make_mlp

    extra = estimator(15, models[EXTRA]["setting"])
    h2 = make_pipeline(estimator(15, 1).steps[0][1], VotingClassifier(
        estimators=[("rf", five.estimator("Random Forest", 2)),
                    ("xgb", five.estimator("XGBoost", 6)), ("mlp", make_mlp(seed=five.SEED))],
        voting="soft", weights=[int(value) for value in models[H2]["setting"].split(":")],
    ))
    for name, model in ((H2, h2), (EXTRA, extra)):
        model.fit(features, labels)
        assert np.array_equal(model.classes_, [0, 1])
        path = out / f"{NAMES[name]}.joblib"
        partial = path.with_suffix(".tmp")
        joblib.dump(model, partial, compress=3)
        partial.replace(path)
        models[name]["model_sha256"] = digest(path)
        print(f"Refit {name} on all {len(labels):,} India rows.", flush=True)

    pd.DataFrame(candidate_rows).to_csv(out / "india_candidate_auc.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(out / "india_cutoff_search.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "india_fold_scores.csv", index=False)
    pd.concat(prediction_rows).to_csv(out / "india_holdout_predictions.csv.gz", index=False)
    sources = [five.DEFAULT_INDIA, SAMPLES / "india.csv", WORK / "laos_shared/sampled/india.csv"]
    manifest = {
        "configuration_rule": "Highest mean ROC-AUC across four India event holdouts, then candidate order.",
        "cutoff_rule": "Highest mean flood F1 on the selected configuration's India event predictions. "
                       "Largest cutoff breaks ties. Scores strictly above cutoff are called flood.",
        "features": five.FEATURES,
        "india_events": list(folds),
        "training_rows": len(labels),
        "india_sources_sha256": {p.relative_to(WORK).as_posix(): digest(p) for p in sources},
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "numpy": np.__version__},
        "models": models,
    }
    temporary = out / "locked_models.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    lock_path = out / "locked_models.json"
    temporary.replace(lock_path)
    print(f"Locked before external evaluation. SHA-256 {digest(lock_path)}", flush=True)


def external_data(region):
    if region == "sylhet":
        root = WORK / "new_country"
        feature_path = root / "results/sampled_predictors.csv"
        source_path = root / "data/test_locations.csv"
        sampling = json.loads((root / "results/sampling_manifest.json").read_text())
        assert digest(feature_path) == sampling["feature_sha256"]
        assert digest(source_path) == sampling["source_sha256"]
        x = pd.read_csv(feature_path, index_col="rid", float_precision="round_trip")
        source = pd.read_csv(source_path, usecols=["flood"])
        assert x.index.equals(source.index) and list(x.columns) == ALL
        x["distance_to_river"] = x.distance_to_river.clip(upper=5000)
        add_aspect(x)
        y = source.flood.to_numpy()
    else:
        x = load_features(region, SAMPLES)
        y = labels_for(region)
    assert len(x) == len(y) and tuple(np.bincount(y)) == REGION_COUNTS[region]
    return x, y


def score_external(out):
    lock = out / "locked_models.json"
    manifest = json.loads(lock.read_text())
    assert all(digest(WORK / path) == checksum for path, checksum in manifest["india_sources_sha256"].items())
    assert manifest["features"] == five.FEATURES
    fitted = {}
    for name, entry in manifest["models"].items():
        path = out / f"{NAMES[name]}.joblib"
        assert digest(path) == entry["model_sha256"]
        fitted[name] = joblib.load(path)
    print(f"Scoring with lock SHA-256 {digest(lock)}", flush=True)
    original_lock = WORK / "locked_transfer/results/locked_selection.json"
    original = json.loads(original_lock.read_text())["fit"]["selected"]
    verify_extra = manifest["models"][EXTRA]["setting"] == original["min_samples_leaf"]
    rows = []
    for region in REGION_COUNTS:
        x, y = external_data(region)
        predictions = pd.DataFrame(dict(rid=x.index, flood=y))
        for name, model in fitted.items():
            cutoff = manifest["models"][name]["cutoff"]
            p = model.predict_proba(x[manifest["features"]])[:, 1]
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            predictions[f"{NAMES[name]}_score"] = p
            predictions[f"{NAMES[name]}_flood_call"] = (p > cutoff).astype(int)
            rows.append(dict(region=region, model=name, cutoff=cutoff, **summarize(y, p, cutoff)))
            print(rows[-1], flush=True)

        if region == "sylhet":
            original_path = WORK / "new_country/results/predictions.csv"
            previous = pd.read_csv(original_path, usecols=["flood", "full_15"], float_precision="round_trip")
            previous_score = previous.full_15
        else:
            original_path = WORK / f"locked_transfer/results/{region}_predictions.csv.gz"
            previous = pd.read_csv(original_path, float_precision="round_trip")
            assert np.array_equal(previous.rid, predictions.rid)
            previous_score = previous.selected
        assert np.array_equal(previous.flood, y)
        if verify_extra:
            np.testing.assert_allclose(predictions.extra_trees_score, previous_score, rtol=0, atol=1e-12)
        predictions.to_csv(out / f"{region}_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(out / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        {"lock": lock_india, "score": score_external}[args.stage](args.out)
