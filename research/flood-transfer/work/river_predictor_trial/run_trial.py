"""Compare fixed 150k Extra Trees feature sets with India-only model selection."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from sample_rivers import COLUMNS, PLACES, SAMPLED, coordinate_digest, digest, points_for_trial

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BASELINE = WORK / "india_events_150k/results"
RESULTS = HERE / "results"
sys.path.insert(0, str(BASELINE.parent))
from run_150k import load_150k
from run_more import CUTOFFS, GROUPS, all_thresholds, estimator, metrics

NAMES = {
    "baseline": "15 original predictors",
    "add": "15 original plus two river predictors",
    "replace": "15 with two river predictors substituted",
}
REPLACED = ("relative_elevation_300m", "channel_fraction_1km")
FEATURES = {
    "baseline": GROUPS[15],
    "add": GROUPS[15] + COLUMNS,
    "replace": [feature for feature in GROUPS[15] if feature not in REPLACED] + COLUMNS,
}


def sample_file(place, *, directory=SAMPLED, columns=COLUMNS, locations=None):
    path = directory / f"{place}.csv"
    receipt_path = directory / f"{place}.json"
    receipt = json.loads(receipt_path.read_text())
    locations = points_for_trial(place) if locations is None else locations
    data = pd.read_csv(path, index_col="rid", float_precision="round_trip")
    assert receipt["coordinate_sha256"] == coordinate_digest(locations)
    assert receipt["feature_sha256"] == digest(path) and receipt["columns"] == columns
    assert data.index.equals(locations.index) and len(data) == receipt["rows"]
    return data, locations, [path, receipt_path]


def baseline_details(reference=BASELINE, reference_key="more", baseline_columns=FEATURES["baseline"]):
    manifest = json.loads((reference / "india_model_lock.json").read_text())
    model = manifest["models"][reference_key]
    assert model.get("rows", model.get("training_rows")) == 150_000
    assert model.get("columns", manifest.get("features")) == baseline_columns
    assert digest(WORK / model["model_path"]) == model["model_sha256"]
    return manifest, model


def india_comparison(*, reference=BASELINE, reference_key="more", feature_sets=FEATURES,
                     names=NAMES, samplers=(sample_file,), results=RESULTS, replaced=REPLACED):
    baseline_lock, baseline = baseline_details(reference, reference_key, feature_sets["baseline"])
    x, labels, files, _, _ = load_150k(write_roster=False)
    assert len(x) == 150_000 and x.index.equals(labels.index)
    for load in samplers:
        features, locations, sources = load("india")
        assert x.index.equals(features.index)
        np.testing.assert_allclose(labels[["lon", "lat"]], locations, atol=1e-12, rtol=0)
        x = x.join(features)
        files.extend(sources)
    y = labels.flooded.to_numpy()
    previous_path = reference / "india_holdout_predictions.csv.gz"
    prior = pd.read_csv(previous_path, float_precision="round_trip").query("model_key == @reference_key")
    old_scores = reference / "india_holdout_scores.csv"
    reference_scores = pd.read_csv(old_scores).query("model_key == @reference_key").set_index("region")
    files.extend([previous_path, reference / "india_model_lock.json", old_scores])
    regions = baseline_lock["selection_regions"]
    excluded = baseline_lock.get("fit_exclusions", baseline_lock.get("additional_regions_excluded_from_fitting_each_holdout"))
    scores, predicted, search, models = [], [], [], {}
    for key, columns in feature_sets.items():
        by_region = {}
        inputs = x[columns]
        for region in regions:
            holdout = labels.region.eq(region).to_numpy()
            fit = ~holdout & ~labels.region.isin(excluded[region]).to_numpy()
            assert int(fit.sum()) == reference_scores.loc[region, "training_rows"]
            if key == "baseline":
                old = prior.loc[prior.region.eq(region)].sort_values("rid")
                np.testing.assert_array_equal(old.rid, np.flatnonzero(holdout))
                np.testing.assert_array_equal(old.flood, y[holdout])
                p = old.score.to_numpy()
            else:
                model = estimator(15, leaf=1, columns=columns).fit(inputs.loc[fit], y[fit])
                p = model.predict_proba(inputs.loc[holdout])[:, 1]
                del model
            by_region[region] = (holdout, p, int(fit.sum()))
            predicted.append(pd.DataFrame(dict(rid=np.flatnonzero(holdout), model_key=key, region=region,
                                               flood=y[holdout], score=p)))
            print(f"{key}: scored {region} holdout", flush=True)

        mean_f1 = np.mean([all_thresholds(y[test], p) for test, p, _ in by_region.values()], axis=0)
        best = np.flatnonzero(np.isclose(mean_f1, mean_f1.max(), rtol=0, atol=1e-12))[-1]
        cutoff = float(CUTOFFS[best])
        search.extend(dict(model_key=key, cutoff=float(t), mean_region_f1=float(f)) for t, f in zip(CUTOFFS, mean_f1))
        folds = [dict(model_key=key, region=region, cutoff=cutoff, training_rows=n, **metrics(y[test], p, cutoff))
                 for region, (test, p, n) in by_region.items()]
        scores.extend(folds)
        if key == "baseline":
            assert cutoff == baseline["cutoff"]
            checkpoint = {field: baseline[field] for field in ("model_path", "model_sha256")}
        else:
            path = results / f"{key}.joblib"
            provisional = path.with_suffix(".tmp")
            full = estimator(15, leaf=1, columns=columns).fit(inputs, y)
            joblib.dump(full, provisional, compress=3)
            del full
            provisional.replace(path)
            checkpoint = {"model_path": path.relative_to(WORK).as_posix(), "model_sha256": digest(path)}
        models[key] = dict(name=names[key], columns=columns, training_rows=len(y), cutoff=cutoff,
                           mean_india_auc=float(np.mean([row["roc_auc"] for row in folds])),
                           mean_india_f1=float(mean_f1[best]), **checkpoint)
        print(f"{key}: India mean AUC {models[key]['mean_india_auc']:.5f}, cutoff {cutoff:.2f}", flush=True)

    # Rank predictors on India holdouts.
    winner = max(models, key=lambda key: (round(models[key]["mean_india_auc"], 12),
                                          round(models[key]["mean_india_f1"], 12)))
    pd.DataFrame(scores).to_csv(results / "india_holdout_scores.csv", index=False)
    pd.DataFrame(search).to_csv(results / "india_cutoff_search.csv", index=False)
    pd.concat(predicted, ignore_index=True).to_csv(results / "india_holdout_predictions.csv.gz", index=False)
    manifest = dict(selection_regions=regions, india_selected_model=winner, models=models, replaced=replaced,
                    ranking="Highest mean ROC-AUC on India holdouts, then mean flood F1, then listed model order.",
                    cutoff_rule="Highest mean India holdout flood F1. Largest tied cutoff wins. Flood is score > cutoff.",
                    fit_exclusions=excluded, inputs={file.relative_to(WORK).as_posix(): digest(file) for file in files})
    temp = results / "india_model_lock.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(results / "india_model_lock.json")
    print(f"Locked using India only. Selected feature set: {winner}", flush=True)


def score_external(*, reference=BASELINE, reference_key="more", samplers=(sample_file,), results=RESULTS):
    lock = json.loads((results / "india_model_lock.json").read_text())
    assert all(digest(WORK / source) == expected for source, expected in lock["inputs"].items())
    sys.path.insert(0, str(WORK))
    from h2_external.run import external_data

    evaluation, tables = {}, {}
    for site in PLACES:
        x, y = external_data(site)
        for load in samplers:
            features, _, _ = load(site)
            assert x.index.equals(features.index)
            x = x.join(features)
        evaluation[site] = (x, y)
        tables[site] = pd.DataFrame(dict(rid=x.index, flood=y))

    records = []
    common = lock["models"]["baseline"]["cutoff"]
    for key, details in lock["models"].items():
        path = WORK / details["model_path"]
        assert digest(path) == details["model_sha256"]
        model = joblib.load(path)
        for site, (x, y) in evaluation.items():
            table = tables[site]
            p = model.predict_proba(x[details["columns"]])[:, 1]
            if key == "baseline":
                previous = pd.read_csv(reference / f"{site}_predictions.csv.gz", float_precision="round_trip")
                np.testing.assert_array_equal(previous.rid, table.rid)
                np.testing.assert_array_equal(previous.flood, y)
                np.testing.assert_allclose(previous[f"{reference_key}_score"], p, rtol=0, atol=1e-12)
            table[f"{key}_score"] = p
            table[f"{key}_flood_call"] = (p > details["cutoff"]).astype(int)
            for policy, threshold in (("india_locked", details["cutoff"]), ("common_baseline", common)):
                records.append(dict(region=site, model_key=key, model=details["name"], cutoff_policy=policy,
                                    cutoff=threshold, **metrics(y, p, threshold)))
            print(f"{key}: scored {site}", flush=True)
        del model

    for site, table in tables.items():
        table.to_csv(results / f"{site}_predictions.csv.gz", index=False)
    pd.DataFrame(records).to_csv(results / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    RESULTS.mkdir(exist_ok=True)
    {"lock": india_comparison, "score": score_external}[parser.parse_args().stage]()
