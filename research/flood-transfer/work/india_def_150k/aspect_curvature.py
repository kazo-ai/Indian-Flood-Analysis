"""Measure the individual effects of aspect and curvature on rainfall-free D."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from no_annual_rain import (
    EXTRA_FEATURES, MODEL as BASELINE, NO_RAIN, OUT as PREVIOUS_SCORES, PRIOR_RESULTS,
    RESULTS as PREVIOUS_RESULTS, SITES, verify_metrics,
)
from run_def import FEATURES, WORK, digest, india_comparison, load_test, locations, metrics, sample_file, verify_india

RESULTS = PRIOR_RESULTS / "aspect_curvature"
OUT = WORK.parent / "outputs/india_150k_aspect_curvature_10_sites.csv"
ASPECT = ("aspect_east", "aspect_north")
VARIANTS = {
    "baseline": NO_RAIN,
    "no_aspect": [name for name in NO_RAIN if name not in ASPECT],
    "no_curvature": [name for name in NO_RAIN if name != "curvature"],
}
NAMES = {
    "baseline": "D without annual rainfall",
    "no_aspect": "D without annual rainfall and aspect",
    "no_curvature": "D without annual rainfall and curvature",
}
NEW_KEYS = ("no_aspect", "no_curvature")


def fit():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    assert [name for name in VARIANTS["no_aspect"] if name != "curvature"] == FEATURES["E"]
    assert [name for name in VARIANTS["no_curvature"] if name not in ASPECT] == FEATURES["E"]
    RESULTS.mkdir(exist_ok=True)
    india_comparison(reference=PREVIOUS_RESULTS, reference_key=BASELINE,
                     feature_sets=VARIANTS, names=NAMES, samplers=(sample_file, *EXTRA_FEATURES),
                     results=RESULTS, replaced=[*ASPECT, "curvature"])
    locked_models()


def locked_models():
    path = "india_model_lock.json"
    lock = json.loads((RESULTS / path).read_text())
    parent = json.loads((PREVIOUS_RESULTS / path).read_text())
    def_lock = json.loads((PRIOR_RESULTS / path).read_text())
    for field in ("fit_exclusions", "selection_regions", "cutoff_rule"):
        assert lock[field] == parent[field] == def_lock[field]
    assert lock["models"]["baseline"]["cutoff"] == parent["models"][BASELINE]["cutoff"]
    assert set(lock["models"]) == set(VARIANTS)
    for path, sha in lock["inputs"].items():
        assert digest(WORK / path) == sha
        if path in parent["inputs"]:
            assert sha == parent["inputs"][path]
    verify_india(lock, features=VARIANTS, results=RESULTS)
    return {**{key: lock["models"][key] for key in NEW_KEYS}, "E": def_lock["models"]["E"]}


def external_tables(archive=PREVIOUS_RESULTS):
    for site in SITES:
        x, labels = load_test(site)
        coords = locations(site)
        # The earlier test loader already appends stream order and Curve Number.
        for fetch in EXTRA_FEATURES[1:]:
            features, _, _ = fetch(site, locations=coords)
            assert features.index.equals(x.index)
            x = x.join(features)
        archived = pd.read_csv(archive / f"{site}_predictions.csv.gz", float_precision="round_trip")
        np.testing.assert_array_equal(labels.rid, archived.rid)
        np.testing.assert_array_equal(labels.flood, archived.flood)
        yield site, (x, archived)


def score_variants(models, new_keys, predictor_count, prior, archive, results_dir, output):
    sites = dict(external_tables(archive))
    records = []
    for key in new_keys:
        config = models[key]
        assert config["training_rows"] == 150_000
        fitted = joblib.load(WORK / config["model_path"])
        columns = config["columns"]
        assert list(fitted.feature_names_in_) == columns
        cutoff = config["cutoff"]
        for site, (x, points) in sites.items():
            probabilities = fitted.predict_proba(x[columns].astype(float))[:, 1]
            points[key + "_score"] = probabilities
            points[key + "_call"] = (probabilities > cutoff).astype(int)
            y = points.flood.to_numpy()
            measured = metrics(y, probabilities, cutoff)
            records.append(dict(site=site, model=key, predictors=predictor_count, cutoff=cutoff,
                                actual_dry=len(y) - int(y.sum()), **measured))
            print(key, site, f"accuracy {measured['accuracy']:.4f}", flush=True)
        del fitted
    result = pd.concat([pd.DataFrame(records), prior], ignore_index=True)[prior.columns]
    result["site"] = pd.Categorical(result.site, categories=SITES, ordered=True)
    result["model"] = pd.Categorical(result.model, categories=list(models), ordered=True)
    result = result.sort_values(["site", "model"])
    expected = len(SITES) * len(models)
    assert len(result) == expected and not result.duplicated(["site", "model"]).any()
    for site, (_, points) in sites.items():
        rows = result.loc[result.site.eq(site)]
        assert set(rows.model) == set(models)
        verify_metrics(rows, points, models)
        columns = ["rid", "flood", *[f"{key}_{kind}" for key in models for kind in ("score", "call")]]
        points[columns].to_csv(results_dir / f"{site}_predictions.csv.gz", index=False)
    draft = output.with_suffix(".tmp")
    result.to_csv(draft, index=False)
    draft.replace(output)
    print(f"Verified all {expected} model–site comparisons.")
    print(result.groupby("model", observed=True)[["accuracy", "roc_auc", "f1", "recall"]].mean().to_string())


def score():
    models = locked_models()
    prior = pd.read_csv(PREVIOUS_SCORES, float_precision="round_trip").query("model == 'E'")
    score_variants(models, NEW_KEYS, 20, prior, PREVIOUS_RESULTS, RESULTS, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    {"lock": fit, "score": score}[parser.parse_args().stage]()
