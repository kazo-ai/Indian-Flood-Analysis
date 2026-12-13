"""Evaluate two independent additions to A using the original India-only folds."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REFERENCE = WORK / "india_def_150k/results"
OUT = WORK.parent / "outputs/india_150k_A_urban_predictors_4_sites.csv"
SUBGROUP = OUT.with_name("india_150k_A_urban_predictors_sao_paulo_by_river_distance.csv")
PREVIOUS_MAP = WORK / "india_ae_blend/sao_paulo_errors.csv"
MODELS = {"built": "A_built", "roads": "A_roads"}
RIVER_SPLIT_M = 1000

sys.path.insert(0, str(REFERENCE.parent))
from run_def import (BASE, OUT as REFERENCE_SCORES, PRIOR, digest, india_comparison, load_test, locations, metrics,
                     sample_file, verify_india)
from no_annual_rain import verify_metrics
from sample import FEATURES, SITES
import joblib
import numpy as np
import pandas as pd
import sklearn


def controls():
    path = "india_model_lock.json"
    return json.loads((REFERENCE / path).read_text()), path


def read_layer(key):
    return partial(sample_file, directory=HERE / key, columns=[FEATURES[key]])


def verified_model(key):
    parent, filename = controls()
    root = HERE / key / "results"
    lock = json.loads((root / filename).read_text())
    model_key = MODELS[key]
    assert all(lock[field] == parent[field] for field in ("selection_regions", "fit_exclusions", "cutoff_rule"))
    assert lock["models"]["baseline"] == parent["models"]["baseline"]
    assert lock["models"][model_key]["training_rows"] == 150_000
    assert all(digest(WORK / path) == sha for path, sha in lock["inputs"].items())
    variants = {"baseline": BASE, model_key: BASE + [FEATURES[key]]}
    verify_india(lock, features=variants, results=root)
    return lock["models"][model_key]


def lock(key):
    assert sklearn.__version__ == "1.8.0"
    results = HERE / key / "results"
    results.mkdir(parents=True, exist_ok=True)
    model = MODELS[key]
    variants = {"baseline": BASE, model: BASE + [FEATURES[key]]}
    names = {"baseline": "A - original 17", model: f"A plus {FEATURES[key]}"}
    india_comparison(reference=PRIOR, reference_key="add", feature_sets=variants, names=names,
                     samplers=(sample_file, read_layer(key)), results=results, replaced=())
    locked = verified_model(key)
    print(f"Verified India-only cutoff for {model}: {locked['cutoff']:.2f}.", flush=True)


def write(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    temp.replace(path)


def sao_paulo_comparison(points, configurations):
    previous = pd.read_csv(PREVIOUS_MAP, float_precision="round_trip",
                           usecols=["rid", "lon", "lat", "flood", "A_call", "distance_to_mapped_river_m"])
    np.testing.assert_array_equal(previous[["rid", "flood", "A_call"]], points[["rid", "flood", "A_call"]])
    data = points.merge(previous.drop(columns=["flood", "A_call"]), on="rid", validate="one_to_one")
    data["more_than_1_km_from_river"] = data.distance_to_mapped_river_m.gt(RIVER_SPLIT_M)
    far = data.more_than_1_km_from_river
    assert int(data.loc[far, "flood"].sum()) == 38 and int((data.loc[far, "flood"] == 0).sum()) == 94
    assert (data.loc[far & data.flood.eq(1), "A_call"] == 0).sum() == 30
    results = []
    for is_far, group in data.groupby("more_than_1_km_from_river"):
        actual = group.flood.to_numpy()
        original = group.A_call.to_numpy()
        for model, config in configurations.items():
            cutoff = config["cutoff"]
            p = group[model + "_score"].to_numpy()
            predicted = p > cutoff
            rescued = (actual == 1) & (original == 0) & predicted
            lost = (actual == 1) & (original == 1) & ~predicted
            performance = metrics(actual, p, cutoff)
            results.append(dict(group=">1 km" if is_far else "≤1 km", model=model, cutoff=cutoff,
                                actual_dry=int((actual == 0).sum()), newly_caught_vs_A=int(rescued.sum()),
                                newly_missed_vs_A=int(lost.sum()), **performance))
    write(data, HERE / "sao_paulo_point_comparison.csv")
    write(pd.DataFrame(results), SUBGROUP)


def score():
    parent, _ = controls()
    models = {"A": parent["models"]["baseline"]} | {model: verified_model(key) for key, model in MODELS.items()}
    reference = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'A'").set_index("site")
    tables = {}
    for site in SITES:
        features, points = load_test(site)
        coords = locations(site)
        for key in MODELS:
            sampled, _, _ = read_layer(key)(site, locations=coords)
            assert features.index.equals(sampled.index) and sampled.notna().all().all()
            features = features.join(sampled)
        saved = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", float_precision="round_trip",
                            usecols=["rid", "flood", "A_score", "A_call"])
        np.testing.assert_array_equal(points[["rid", "flood"]], saved[["rid", "flood"]])
        np.testing.assert_allclose(points.prior_score, saved.A_score, atol=1e-12, rtol=0)
        tables[site] = (features, saved)

    for model in MODELS.values():
        config = models[model]
        fitted = joblib.load(WORK / config["model_path"])
        assert list(fitted.feature_names_in_) == config["columns"]
        fitted.set_params(extratreesclassifier__n_jobs=4)
        for features, points in tables.values():
            p = fitted.predict_proba(features[config["columns"]].astype(float))[:, 1]
            points[model + "_score"] = p
            points[model + "_call"] = (p > config["cutoff"]).astype(int)
        del fitted

    records = []
    for site, (_, points) in tables.items():
        y = points.flood.to_numpy()
        rows = []
        for model, config in models.items():
            measured = metrics(y, points[model + "_score"].to_numpy(), config["cutoff"])
            if model == "A":
                np.testing.assert_allclose(list(measured.values()), reference.loc[site, list(measured)].to_numpy(float),
                                           atol=1e-12, rtol=0)
            rows.append(dict(site=site, model=model, predictors=len(config["columns"]), cutoff=config["cutoff"],
                             actual_dry=int((y == 0).sum()), **measured))
        table = pd.DataFrame(rows)
        verify_metrics(table, points, models)
        records.append(table)
        write(points, HERE / f"{site}_predictions.csv.gz")
    result = pd.concat(records, ignore_index=True)
    assert len(result) == 12 and not result.duplicated(["site", "model"]).any()
    sao_paulo_comparison(tables["sao_paulo"][1], models)
    write(result, OUT)
    print(result.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "f1", "recall"]].mean().to_string(),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    parser.add_argument("layer", nargs="?", choices=tuple(MODELS))
    args = parser.parse_args()
    if args.stage == "lock":
        if not args.layer:
            parser.error("Specify built or roads to lock a model.")
        lock(args.layer)
    else:
        score()
