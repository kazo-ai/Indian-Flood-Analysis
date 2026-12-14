"""Compare H2 with the released A and E Extra Trees fits on identical inputs."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_input(record, input_path):
    path = input_path / record["path"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Input checksum mismatch for {path}")
    return pd.read_csv(path, float_precision="round_trip")


def select_cutoff(holdouts, cutoffs):
    means = []
    for group in holdouts:
        y = group.flood.to_numpy(dtype=bool)
        called = group.score.to_numpy()[:, None] > cutoffs[None, :]
        caught = (called & y[:, None]).sum(axis=0)
        means.append(2 * caught / (y.sum() + called.sum(axis=0)))
    curve = np.mean(means, axis=0)
    index = np.flatnonzero(np.isclose(curve, curve.max(), rtol=0, atol=1e-12))[-1]
    return float(cutoffs[index]), curve


def metrics(flood, scores, cutoff):
    flood = np.asarray(flood, dtype=bool)
    called = scores > cutoff
    flood_total = int(flood.sum())
    dry_total = len(flood) - flood_total
    tp = int((flood & called).sum())
    fp = int((~flood & called).sum())
    return {
        "n": len(flood), "accuracy": (tp + dry_total - fp) / len(flood),
        "roc_auc": roc_auc_score(flood, scores), "f1": 2 * tp / (flood_total + tp + fp),
        "caught_flood": tp, "actual_flood": flood_total, "missed_flood": flood_total - tp,
        "false_alarms": fp, "actual_dry": dry_total,
    }


def fit_model(frame, features, fit_mask, tuning, weights):
    preprocessor = tuning.estimator(15, leaf=1, columns=features).steps[0][1]
    vote = VotingClassifier(
        estimators=[
            ("rf", tuning.component("Random Forest", 2)),
            ("xgb", tuning.component("XGBoost", 6)),
            ("mlp", make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300,
                              random_state=42),
            )),
        ],
        voting="soft", weights=weights, verbose=True,
    )
    pipeline = make_pipeline(preprocessor, vote)
    with threadpool_limits(limits=1, user_api="blas"):
        pipeline.fit(frame.loc[fit_mask, features], frame.loc[fit_mask, "flood"])
    np.testing.assert_array_equal(pipeline.classes_, [0, 1])
    return pipeline


def fit_models(research, inputs, output, manifest):
    work = research / "work"
    for sub in ("laos_shared", "locked_transfer", "five_model_india"):
        sys.path.insert(0, str(work / sub))
    import benchmark as five
    import benchmark_locked

    class Tuning:
        estimator = staticmethod(benchmark_locked.estimator)
        component = staticmethod(five.estimator)

    archive = json.loads((work / "h2_external/results/locked_models.json").read_text())
    settings = archive["models"]["H2 soft voting"]["setting"]
    weights = [int(weight) for weight in settings.split(":")]
    assert weights == [2, 2, 1] and sklearn.__version__ == manifest["versions"]["scikit-learn"]
    frame = verified_input(manifest["training_snapshot"], inputs)
    assert len(frame) == 150_000 and frame.flood.value_counts().sort_index().tolist() == [75_000, 75_000]
    assert frame.rid.is_unique
    reference = pd.read_csv(work / "india_def_150k/results/india_holdout_scores.csv")
    regions = ("Assam", "Bihar", "Kerala")
    # Original holdout and fit masks include the regional exclusions used for A and E.
    masks = {region: (frame[f"{region}_holdout"].astype(bool), frame[f"{region}_fit"].astype(bool))
             for region in regions}
    for region, (hold, fit) in masks.items():
        expected = reference.loc[reference.region.eq(region) & reference.model_key.eq("baseline")].iloc[0]
        assert int(hold.sum()) == expected.n and int(fit.sum()) == expected.training_rows
        assert not (hold & fit).any()

    lock = {
        "training_rows": len(frame), "training_sha256": manifest["training_snapshot"]["sha256"],
        "weights_rf_xgb_mlp": weights, "seed": 42, "india_holdouts": list(regions),
        "cutoff_rule": "Maximum unweighted mean flood F1 on India holdouts; largest cutoff breaks ties.",
        "cutoff_grid": benchmark_locked.CUTOFFS.tolist(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("scikit-learn", "xgboost", "numpy", "pandas", "joblib")},
        "models": {},
    }
    fold_rows, all_predictions, cutoff_rows = [], [], []
    for family, baseline in manifest["models"].items():
        features = baseline["columns"]
        folds = []
        for region, (hold, fit) in masks.items():
            print(f"H2/{family} · fitting with {region} withheld ({fit.sum():,} rows)", flush=True)
            model = fit_model(frame, features, fit, Tuning, weights)
            scores = model.predict_proba(frame.loc[hold, features])[:, 1]
            folds.append(pd.DataFrame({
                "predictor_set": family, "region": region, "rid": frame.loc[hold, "rid"],
                "flood": frame.loc[hold, "flood"], "score": scores,
            }))
            del model
        cutoff, curve = select_cutoff(folds, benchmark_locked.CUTOFFS)
        cutoff_rows.extend(dict(predictor_set=family, cutoff=t, mean_india_f1=f1)
                           for t, f1 in zip(benchmark_locked.CUTOFFS, curve))
        for fold in folds:
            region = fold.region.iloc[0]
            fold_rows.append(dict(predictor_set=family, region=region, cutoff=cutoff,
                                  **metrics(fold.flood, fold.score.to_numpy(), cutoff)))
        all_predictions.extend(folds)
        print(f"H2/{family} · locked cutoff {cutoff:.2f}; refitting on all 150,000 India rows", flush=True)
        model = fit_model(frame, features, np.ones(len(frame), dtype=bool), Tuning, weights)
        filename = output / f"h2_{family.lower()}_150k.joblib"
        temp = filename.with_suffix(".tmp")
        joblib.dump(model, temp, compress=3)
        temp.replace(filename)
        del model
        lock["models"][family] = {
            "path": filename.name, "sha256": digest(filename), "columns": features,
            "predictor_families": baseline["predictors"], "cutoff": cutoff,
        }
    pd.DataFrame(fold_rows).to_csv(output / "india_holdout_scores.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(output / "india_holdout_predictions.csv.gz", index=False)
    pd.DataFrame(cutoff_rows).to_csv(output / "india_cutoff_search.csv", index=False)
    path = output / "locked_models.json"
    path.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Lock verified before opening external benchmarks: {digest(path)}", flush=True)


def score_models(research, inputs, output, manifest):
    lock = json.loads((output / "locked_models.json").read_text())
    assert lock["training_sha256"] == manifest["training_snapshot"]["sha256"]
    benchmarks = {site: verified_input(record, inputs) for site, record in manifest["benchmark"].items()}
    reference = pd.read_csv(research / manifest["reference_metrics"])
    results, predictions = [], []
    for family, locked in lock["models"].items():
        path = output / locked["path"]
        assert digest(path) == locked["sha256"] and locked["columns"] == manifest["models"][family]["columns"]
        model = joblib.load(path)
        for site, frame in benchmarks.items():
            old = reference.loc[reference.model.eq(family) & reference.site.eq(site)].iloc[0]
            assert len(frame) == old.n and int(frame.flood.sum()) == old.actual_flood
            assert len(frame) - int(frame.flood.sum()) == old.actual_dry and frame.rid.is_unique
            scores = model.predict_proba(frame[locked["columns"]])[:, 1]
            h2_row = metrics(frame.flood, scores, locked["cutoff"])
            results.extend([
                {"site": site, "predictor_set": family, "model": "Extra Trees", "cutoff": old.cutoff,
                 **{name: old[name] for name in h2_row}},
                {"site": site, "predictor_set": family, "model": "H2 soft voting", "cutoff": locked["cutoff"],
                 **h2_row},
            ])
            predictions.append(pd.DataFrame({
                "site": site, "predictor_set": family, "rid": frame.rid, "flood": frame.flood, "score": scores,
            }))
            print(f"{site} · set {family} · H2 {h2_row['accuracy']:.4%} · Extra Trees {old.accuracy:.4%}",
                  flush=True)
        del model
    pd.DataFrame(results).to_csv(output / "external_scores.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "external_h2_predictions.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--research", type=Path, default=ROOT)
    parser.add_argument("--inputs", type=Path, help="Directory containing the original local_data files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.research / "models.json").read_text())
    section = fit_models if args.stage == "fit" else score_models
    section(args.research, args.inputs or args.research, args.output, manifest)


if __name__ == "__main__":
    main()
