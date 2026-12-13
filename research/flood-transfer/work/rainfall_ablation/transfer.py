"""Refit the paired Extra Trees models and test with fixed India cutoffs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from rainfall import FEATURE, INDIA
from run import CUTOFFS, GROUPS, VARIANTS, all_thresholds, build_model, digest, load_features, summarize

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = WORK / "locked_transfer/sampled"
INDIA_RAINFALL = HERE / "rainfall/india_extra_predictor.csv"
EXTERNAL_RAINFALL = HERE / "external_rainfall"
REGIONS = ("laos", "yangon", "yeoju", "sylhet")
LOCK_NAME = "india_model_lock.json"


def lock_india(out, *, variants=VARIANTS, feature_name=FEATURE, india_feature=INDIA_RAINFALL,
               holdouts=HERE / "results"):
    x = load_features("india", SAMPLES)[GROUPS[15]].copy()
    source = pd.read_csv(INDIA, usecols=["event", "flooded"])
    feature = pd.read_csv(india_feature, index_col="rid")
    assert x.index.equals(source.index) and x.index.equals(feature.index) and len(x) == 32_000
    assert list(feature) == [feature_name]
    x[feature_name] = feature[feature_name]
    models, sweep = {}, []
    sources = [INDIA, india_feature, SAMPLES / "india.csv", WORK / "laos_shared/sampled/india.csv"]
    for key, name in variants.items():
        p_path = holdouts / f"{key}_holdout_predictions.csv.gz"
        p = pd.read_csv(p_path, float_precision="round_trip")
        assert np.array_equal(p.rid, source.index) and np.array_equal(p.event, source.event)
        assert np.array_equal(p.flood, source.flooded)
        assert p.groupby("region").size().to_dict() == {"Assam": 16000, "Bihar": 8000, "Kerala": 8000}
        assert p.region.eq(p.event.str.split("_").str[0].str.title()).all()
        assert p.score.between(0, 1).all()
        f1 = np.mean([all_thresholds(g.flood.to_numpy(), g.score.to_numpy())
                      for _, g in p.groupby("region")], axis=0)
        optimum = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
        cutoff = float(CUTOFFS[optimum])
        sweep.extend(dict(variant=name, cutoff=float(candidate), mean_regional_f1=float(value))
                     for candidate, value in zip(CUTOFFS, f1))
        added = key != "baseline"
        cols = [*GROUPS[15], feature_name] if added else GROUPS[15]
        model = build_model(added, feature_name).fit(x[cols], source.flooded)
        assert np.array_equal(model.classes_, [0, 1])
        path = out / f"{key}.joblib"
        partial = path.with_suffix(".tmp")
        joblib.dump(model, partial, compress=3)
        partial.replace(path)
        sources.append(p_path)
        models[key] = {
            "name": name, "cutoff": cutoff, "features": cols, "model_sha256": digest(path),
            "india_selection_mean_regional_f1": float(f1[optimum]),
        }
        print(f"{name}: refit on {len(x):,} India rows. India-selected cutoff {cutoff:.2f}.", flush=True)

    pd.DataFrame(sweep).to_csv(out / "india_cutoff_search.csv", index=False)
    lock = {
        "training_rows": len(x),
        "cutoff_rule": "Maximize mean flood F1 across Assam (both years), Bihar and Kerala "
                       "out-of-region India scores. Higher cutoff breaks ties. Strictly above calls flood.",
        "india_sources_sha256": {p.relative_to(WORK).as_posix(): digest(p) for p in sources},
        "models": models,
    }
    temporary = out / "india_model_lock.tmp"
    temporary.write_text(json.dumps(lock, indent=2) + "\n")
    temporary.replace(out / LOCK_NAME)
    print(f"India lock SHA-256 {digest(out / LOCK_NAME)}", flush=True)


def score_external(out, *, feature_name=FEATURE, external_features=EXTERNAL_RAINFALL,
                   missing_column="missing_heavy_rain"):
    lock_path = out / LOCK_NAME
    lock = json.loads(lock_path.read_text())
    assert all(digest(WORK / p) == h for p, h in lock["india_sources_sha256"].items())
    fitted = {}
    for key, spec in lock["models"].items():
        model_path = out / f"{key}.joblib"
        assert digest(model_path) == spec["model_sha256"]
        fitted[key] = joblib.load(model_path)
    print(f"Using India lock SHA-256 {digest(lock_path)}", flush=True)

    sys.path.insert(0, str(WORK))
    from h2_external.run import external_data

    metadata = json.loads((external_features / "metadata.json").read_text())
    rows = []
    for region in REGIONS:
        x, y = external_data(region)
        feature_path = external_features / f"{region}.csv"
        extra = pd.read_csv(feature_path, index_col="rid")
        assert digest(feature_path) == metadata["features_sha256"][region]
        assert extra.index.equals(x.index) and list(extra.columns) == [feature_name]
        missing_count = int(extra[feature_name].isna().sum())
        assert missing_count == metadata["rows_by_site"][region]["missing"]
        x[feature_name] = extra[feature_name]
        predictions = pd.DataFrame({"rid": x.index, "flood": y})
        for key, model in fitted.items():
            spec = lock["models"][key]
            p = model.predict_proba(x[spec["features"]])[:, 1]
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            for policy, cutoff in (("india_locked", spec["cutoff"]), ("fixed_0.50", 0.50)):
                metrics = summarize(y, p, cutoff)
                metrics["balanced_accuracy"] = balanced_accuracy_score(y, p > cutoff)
                rows.append(dict(region=region, variant=spec["name"], model_key=key, cutoff_policy=policy,
                                 cutoff=cutoff, **{missing_column: missing_count}, **metrics))
            predictions[f"{key}_score"] = p
            predictions[f"{key}_flood_call"] = (p > spec["cutoff"]).astype(int)
            print(rows[-2], flush=True)
        prior = pd.read_csv(WORK / f"h2_external/results/{region}_predictions.csv.gz", float_precision="round_trip")
        assert np.array_equal(prior.rid, predictions.rid) and np.array_equal(prior.flood, y)
        np.testing.assert_allclose(prior.extra_trees_score, predictions.baseline_score, atol=1e-12, rtol=0)
        predictions.to_csv(out / f"{region}_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(out / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    args = parser.parse_args()
    results = HERE / "transfer_results"
    results.mkdir(exist_ok=True)
    {"lock": lock_india, "score": score_external}[args.stage](results)
