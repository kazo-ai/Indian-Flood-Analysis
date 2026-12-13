"""Test the effect of removing annual rainfall from D on the same Indian cohort."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from run_def import (
    COUNTS, EXTRA, FEATURES, OUT as PRIOR_SCORES, RESULTS as PRIOR_RESULTS, SAMPLERS,
    SITES, WORK, digest, india_comparison, load_test, locations, metrics, sample_file,
    verify_india,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

RESULTS = PRIOR_RESULTS / "no_annual_rain"
OUT = WORK.parent / "outputs/india_150k_D_no_annual_rain_10_sites.csv"
MODEL = "D_no_rain"
SITES = tuple(site for site in SITES if site not in {"oman", "shebelle"})
NO_RAIN = [name for name in FEATURES["D"] if name != "rainfall"]
VARIANTS = {"baseline": FEATURES["D"], MODEL: NO_RAIN}
NAMES = {"baseline": "D", MODEL: "D without annual rainfall"}
EXTRA_FEATURES = (EXTRA, SAMPLERS["soil"], SAMPLERS["water"], SAMPLERS["density_scaled"])


def fit():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    assert set(FEATURES["E"]) == set(NO_RAIN) - {"aspect_east", "aspect_north", "curvature"}
    RESULTS.mkdir(exist_ok=True)
    india_comparison(reference=PRIOR_RESULTS, reference_key="D", feature_sets=VARIANTS, names=NAMES,
                     samplers=(sample_file, *EXTRA_FEATURES), results=RESULTS, replaced=["rainfall"])
    verify_lock()


def verify_lock():
    lock = json.loads((RESULTS / "india_model_lock.json").read_text())
    original = json.loads((PRIOR_RESULTS / "india_model_lock.json").read_text())
    for field in ("fit_exclusions", "selection_regions", "cutoff_rule"):
        assert lock[field] == original[field]
    assert lock["models"]["baseline"]["cutoff"] == original["models"]["D"]["cutoff"]
    assert set(lock["models"]) == set(VARIANTS)
    for path, sha in lock["inputs"].items():
        assert digest(WORK / path) == sha
        if path in original["inputs"]:
            assert sha == original["inputs"][path]
    verify_india(lock, features=VARIANTS, results=RESULTS)
    return {"D": original["models"]["D"], MODEL: lock["models"][MODEL], "E": original["models"]["E"]}


def verify_metrics(rows, points, models):
    y = points.flood
    for row in rows.itertuples():
        assert row.cutoff == models[row.model]["cutoff"]
        scores = points[row.model + "_score"]
        call = scores > row.cutoff
        np.testing.assert_array_equal(call, points[row.model + "_call"])
        tn, fp, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
        assert (row.caught_flood, row.false_alarms, row.missed_flood, row.true_negatives) == (tp, fp, fn, tn)
        assert (row.actual_flood, row.actual_dry, row.n) == (tp + fn, tn + fp, len(y))
        np.testing.assert_allclose([accuracy_score(y, call), roc_auc_score(y, scores), f1_score(y, call)],
                                   [row.accuracy, row.roc_auc, row.f1], atol=1e-12, rtol=0)


def score():
    models = verify_lock()
    config = models[MODEL]
    assert config["training_rows"] == 150_000
    fitted = joblib.load(WORK / config["model_path"])
    assert list(fitted.feature_names_in_) == NO_RAIN
    prior = pd.read_csv(PRIOR_SCORES, float_precision="round_trip")
    groups = []
    for site in SITES:
        x, points = load_test(site)
        coords = locations(site)
        # The test loader already joins the original stream order and Curve Number.
        for fetch in EXTRA_FEATURES[1:]:
            features, _, _ = fetch(site, locations=coords)
            assert features.index.equals(x.index)
            x = x.join(features)
        saved = pd.read_csv(PRIOR_RESULTS / f"{site}_predictions.csv.gz", float_precision="round_trip")
        np.testing.assert_array_equal(points.rid, saved.rid)
        np.testing.assert_array_equal(points.flood, saved.flood)
        y = points.flood.to_numpy()
        p = fitted.predict_proba(x[NO_RAIN].astype(float))[:, 1]
        cutoff = config["cutoff"]
        saved[MODEL + "_score"] = p
        saved[MODEL + "_call"] = (p > cutoff).astype(int)
        record = dict(site=site, model=MODEL, predictors=COUNTS["D"] - 1, cutoff=cutoff,
                      actual_dry=len(y) - int(y.sum()), **metrics(y, p, cutoff))
        comparisons = prior.loc[prior.site.eq(site) & prior.model.isin(("D", "E"))]
        assert comparisons.model.to_list() == ["D", "E"]
        rows = pd.concat([comparisons.iloc[:1], pd.DataFrame([record]), comparisons.iloc[1:]])
        verify_metrics(rows, saved, models)
        columns = ["rid", "flood", *[f"{m}_{kind}" for m in models for kind in ("score", "call")]]
        saved[columns].to_csv(RESULTS / f"{site}_predictions.csv.gz", index=False)
        groups.append(rows)
        print(site, f"accuracy {record['accuracy']:.4f}", flush=True)
    result = pd.concat(groups, ignore_index=True)
    assert len(result) == 30 and not result.duplicated(["site", "model"]).any()
    draft = OUT.with_suffix(".tmp")
    result.to_csv(draft, index=False)
    draft.replace(OUT)
    print(result.groupby("model")[["accuracy", "roc_auc", "f1", "recall"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    {"lock": fit, "score": score}[parser.parse_args().stage]()
