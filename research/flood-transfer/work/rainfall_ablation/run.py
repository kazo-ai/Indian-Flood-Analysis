"""Paired Extra Trees benchmark with whole Indian regions held out."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from rainfall import FEATURE, INDIA

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "locked_transfer"))
from benchmark_locked import CUTOFFS, GROUPS, all_thresholds, digest, estimator, load_features, summarize

REGIONS = {"assam_2020": "Assam", "assam_2022": "Assam",
           "bihar_2020": "Bihar", "kerala_2018": "Kerala"}
VARIANTS = {"baseline": "15 predictors", "rainfall": "15 + heavy-rainfall climatology"}


def build_model(added, feature_name=FEATURE):
    model = estimator(15, leaf=1)
    if added:
        encoder = model.steps[0][1]
        (name, imputer, columns), *categorical = encoder.transformers
        encoder.set_params(transformers=[(name, imputer, [*columns, feature_name]), *categorical])
    return model


def predict(features, y, training, testing, added, feature_name):
    model = build_model(added, feature_name)
    model.fit(features.loc[training], y[training])
    return model.predict_proba(features.loc[testing])[:, 1]


def benchmark(variant, *, variants=VARIANTS, feature_name=FEATURE,
              feature_path=HERE / "rainfall/india_extra_predictor.csv", out=HERE / "results"):
    samples = WORK / "locked_transfer/sampled"
    x = load_features("india", samples)[GROUPS[15]].copy()
    source = pd.read_csv(INDIA, usecols=["event", "flooded"])
    assert x.index.equals(source.index) and set(source.event) == set(REGIONS)
    regions = source.event.map(REGIONS).to_numpy()
    y = source.flooded.to_numpy()
    assert source.groupby(["event", "flooded"]).size().tolist() == [4000] * 8
    added = variant != "baseline"
    if added:
        extra = pd.read_csv(feature_path, index_col="rid")
        assert extra.index.equals(x.index) and list(extra.columns) == [feature_name]
        assert np.isfinite(extra[feature_name].dropna()).all()
        for region in sorted(set(regions)):
            assert extra.loc[regions == region, feature_name].notna().any()
        x[feature_name] = extra[feature_name]

    out.mkdir(exist_ok=True)
    masks = {region: regions == region for region in sorted(set(regions))}
    single = {}
    for region, train in masks.items():
        # Use inner-region predictions to choose the cutoff.
        p = predict(x, y, training=train, testing=~train, added=added, feature_name=feature_name)
        single[region] = {other: p[mask[~train]] for other, mask in masks.items() if other != region}

    results, heldout, threshold_search = [], [], []
    for region, test in masks.items():
        first, second = (other for other in masks if other != region)
        inner = [(first, second), (second, first)]
        f1 = np.mean([all_thresholds(y[masks[validation]], single[train][validation])
                      for train, validation in inner], axis=0)
        ties = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
        cutoff = float(CUTOFFS[ties[-1]])
        threshold_search.extend(dict(held_out_region=region, cutoff=float(t), mean_inner_f1=float(v))
                                for t, v in zip(CUTOFFS, f1))

        p = predict(x, y, training=~test, testing=test, added=added, feature_name=feature_name)
        labels = y[test]
        heldout.append(pd.DataFrame(dict(rid=np.flatnonzero(test), region=region, event=source.event.to_numpy()[test],
                                         flood=labels, score=p, tuned_cutoff=cutoff)))
        for policy, threshold in (("inner_tuned", cutoff), ("fixed_0.50", 0.50)):
            metrics = summarize(labels, p, threshold)
            metrics["balanced_accuracy"] = balanced_accuracy_score(labels, p > threshold)
            results.append(dict(variant=variants[variant], region=region, cutoff_policy=policy,
                                cutoff=threshold, training_points=int((~test).sum()), **metrics))
        print(results[-2], flush=True)

    pd.DataFrame(results).to_csv(out / f"{variant}_fold_scores.csv", index=False)
    pd.DataFrame(threshold_search).to_csv(out / f"{variant}_threshold_search.csv", index=False)
    pd.concat(heldout, ignore_index=True).sort_values("rid").to_csv(
        out / f"{variant}_holdout_predictions.csv.gz", index=False)
    paths = [INDIA, samples / "india.csv", WORK / "laos_shared/sampled/india.csv"]
    if added:
        paths.append(feature_path)
    (out / f"{variant}_inputs.json").write_text(json.dumps({
        "features": x.columns.tolist(),
        "region_by_event": REGIONS,
        "model": "Extra Trees, 400 trees, min_samples_leaf=1, max_features=sqrt, "
                 "balanced class weights, seed 42",
        "thresholds": "Choose by mean flood F1 in the two inner validation regions. "
                      "Higher cutoff breaks ties. Also score at a common 0.50 cutoff.",
        "source_sha256": {path.relative_to(WORK).as_posix(): digest(path) for path in paths},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    benchmark(parser.parse_args().variant)
