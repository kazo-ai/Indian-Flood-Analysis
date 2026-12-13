"""Compare the frozen India-only 15 and 14 predictor models at a new site."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import ee
import joblib
import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ABLATION = WORK / "predictor_ablation"
LOCKED = WORK / "locked_transfer"
sys.path.insert(0, str(ABLATION))
from ablate import atomic_json, india_data, make_model, source_fingerprints
from benchmark_locked import ADDED, add_aspect, digest, load_features, summarize
from extract_common import ALL, extra_predictors, fetch_chunk, predictors, save_csv

OUTPUT = HERE / "results"
SOURCE = HERE / "data/test_locations.csv"


def freeze(out):
    previous_lock = LOCKED / "results/locked_selection.json"
    ablation_lock = ABLATION / "results/locked_ablation.json"
    primary = json.loads(previous_lock.read_text())["fit"]["selected"]
    ablation = json.loads(ablation_lock.read_text())
    reduced = ablation["ablations"]["local_relief"]
    assert source_fingerprints() == ablation["source_sha256"]
    assert primary["cutoff"] == .26 and reduced["cutoff"] == .29
    assert set(primary["features"]) - set(reduced["features"]) == {"relief_300m"}
    assert set(reduced["features"]) <= set(primary["features"])
    full_model_path = LOCKED / "results/selected.joblib"
    assert digest(full_model_path) == primary["model_sha256"]

    # Refit the India model and check it against the archived scores.
    x, y, _ = india_data()
    cols = reduced["features"]
    slim = make_model(cols, reduced["min_samples_leaf"]).fit(x[cols], y)
    comparisons = {}
    for region in ("laos", "yangon", "yeoju"):
        old = pd.read_csv(ABLATION / f"results/{region}_predictions.csv.gz", float_precision="round_trip")
        if region == "yeoju":
            old = old.sample(4096, random_state=42)
        feats = load_features(region, LOCKED / "sampled")
        score = slim.predict_proba(feats.loc[old.rid, cols])[:, 1]
        desired = old["without_local_relief"].to_numpy()
        assert np.allclose(score, desired, rtol=0, atol=1e-12)
        assert np.array_equal(score > reduced["cutoff"], desired > reduced["cutoff"])
        comparisons[region] = {"predictions_checked": len(old), "max_absolute_difference": float(np.max(np.abs(score-desired)))}
    slim_model_path = out / "without_local_relief.joblib"
    partial = out / "without_local_relief.tmp"
    joblib.dump(slim, partial, compress=3)
    partial.replace(slim_model_path)
    statement = {
        "sklearn": sklearn.__version__,
        "india_source_sha256": source_fingerprints(),
        "prior_ablation_sha256": digest(ablation_lock),
        "prior_full_lock_sha256": digest(previous_lock),
        "recreated_fit_verification": comparisons,
        "models": {
            "full_15": {"cutoff": primary["cutoff"], "features": primary["features"], "sha256": primary["model_sha256"]},
            "without_local_relief_14": {"cutoff": reduced["cutoff"], "features": cols, "sha256": digest(slim_model_path)},
        },
    }
    atomic_json(statement, out / "frozen_models.json")
    print("Frozen-model manifest SHA-256", digest(out / "frozen_models.json"), flush=True)
    print(comparisons, flush=True)


def read_source(path):
    points = pd.read_csv(path, dtype={"point_id": str})
    assert list(points.index) == list(range(len(points)))
    assert points["point_id"].is_unique and not points[["lon", "lat"]].isna().any().any()
    assert points["flood"].isin([0, 1]).all() and points["flood"].nunique() == 2
    assert points.lon.between(87.5, 93).all() and points.lat.between(20, 27).all()
    points.index.name = "rid"
    return points


def extract(path, out, workers):
    locations = read_source(path).sort_values(["lon", "lat"])
    assert (out / "frozen_models.json").exists()
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(185_000)
    image, grid = predictors()
    image = image.addBands(extra_predictors()).select(ALL)
    ranges = [locations.iloc[i:i+1250] for i in range(0, len(locations), 1250)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(fetch_chunk, image, grid, ALL, part, out / f"tile_{digest(path)[:12]}_{j:04}.csv")
            for j, part in enumerate(ranges)
        ]
        table = pd.concat([job.result() for job in jobs]).sort_index()
    assert np.array_equal(table.index, np.arange(len(locations)))
    assert table.notna().any(axis=0).all()
    save_csv(table, out / "sampled_predictors.csv")
    atomic_json({"source_sha256": digest(path), "source_rows": len(locations),
                 "feature_sha256": digest(out / "sampled_predictors.csv"),
                 "missing": {k: int(v) for k, v in table.isna().sum().items() if v}},
                out / "sampling_manifest.json")


def score(path, out):
    labels = read_source(path)
    sample_path = out / "sampled_predictors.csv"
    features = pd.read_csv(sample_path, index_col="rid", float_precision="round_trip")
    assert features.index.equals(labels.index)
    assert list(features.columns) == ALL and np.isfinite(features.fillna(0)).to_numpy().all()
    assert (features.slope.between(0, 90) | features.slope.isna()).all()
    assert (features.channel_fraction_1km.between(0, 1) | features.channel_fraction_1km.isna()).all()
    sampling = json.loads((out / "sampling_manifest.json").read_text())
    assert sampling["source_sha256"] == digest(path) and sampling["feature_sha256"] == digest(sample_path)
    features["distance_to_river"] = features.distance_to_river.clip(upper=5_000)
    add_aspect(features)
    manifest = json.loads((out / "frozen_models.json").read_text())
    assert manifest["india_source_sha256"] == source_fingerprints()
    models = {"full_15": LOCKED / "results/selected.joblib",
              "without_local_relief_14": out / "without_local_relief.joblib"}
    y = labels.flood.to_numpy()
    predictions = labels.copy()
    rows = []
    for variant, model_path in models.items():
        entry = manifest["models"][variant]
        assert digest(model_path) == entry["sha256"]
        clf = joblib.load(model_path)
        probability = clf.predict_proba(features[entry["features"]])[:, 1]
        predictions[variant] = probability
        predictions[f"{variant}_flood_call"] = (probability > entry["cutoff"]).astype(int)
        rows.append(dict(model=variant, cutoff=entry["cutoff"], **summarize(y, probability, entry["cutoff"])))
    scores = pd.DataFrame(rows)
    save_csv(predictions, out / "predictions.csv")
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.to_string(index=False), flush=True)


if __name__ == "__main__":
    assert sklearn.__version__ == "1.8.0"
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "extract", "score"])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "freeze":
        freeze(args.out)
    elif args.stage == "extract":
        extract(args.source, args.out, args.workers)
    else:
        score(args.source, args.out)
