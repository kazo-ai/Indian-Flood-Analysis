"""Test event-balanced training with E's predictors and India-only cutoff selection."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from aspect_curvature import external_tables
from india_cutoffs import BOUNDARIES, added_splits, cutoff_sweep, original_folds
from no_annual_rain import EXTRA_FEATURES, SITES, verify_metrics
from run_def import FEATURES, OUT as E_SCORES, RESULTS as ARCHIVE, WORK, digest, metrics, sample_file
from run_trial import estimator, load_150k

RESULTS = ARCHIVE / "event_balanced_e"
OUT = WORK.parent / "outputs/india_150k_E_event_balanced_10_sites.csv"
E = FEATURES["E"]
BASELINE = "E"
SAME_FOLDS = "E_expanded_cutoff"
WEIGHTED = "E_event_balanced"


def predict(x, y, labels, train, test, *, weighted):
    model = estimator(15, leaf=1, columns=E)
    if weighted:
        training = labels.loc[train, ["event", "flooded"]]
        sizes = training.groupby(["event", "flooded"]).event.transform("size")
        weights = (1 / sizes).to_numpy()
        weights = weights / weights.mean()
        by_class = training.assign(weight=weights).groupby(["event", "flooded"]).weight.sum()
        assert by_class.groupby(level="event").size().eq(2).all()
        np.testing.assert_allclose(by_class.to_numpy(), by_class.iloc[0], atol=1e-12, rtol=0)
        model.fit(x.loc[train], y[train], extratreesclassifier__sample_weight=weights)
    else:
        model.fit(x.loc[train], y[train])
    return model.predict_proba(x.loc[test])[:, 1] if test is not None else model


def locked_cutoff(points):
    sweep = cutoff_sweep(points)
    return float(sweep.cutoff[np.isclose(sweep.mean_f1, sweep.mean_f1.max(), atol=1e-12, rtol=0)].max())


def lock():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    reference_path = ARCHIVE / "india_model_lock.json"
    reference = json.loads(reference_path.read_text())
    e = reference["models"]["E"]
    assert e["columns"] == E and e["training_rows"] == 150_000
    assert digest(WORK / e["model_path"]) == e["model_sha256"]
    x, labels, source_files, _, _ = load_150k(write_roster=False)
    assert x.index.equals(labels.index) and len(labels) == 150_000
    for sampler in (sample_file, *EXTRA_FEATURES):
        values, locations, files = sampler("india")
        assert x.index.equals(values.index)
        np.testing.assert_allclose(labels[["lon", "lat"]], locations, rtol=0, atol=1e-12)
        x = x.join(values)
        source_files.extend(files)
    assert all(digest(path) == reference["inputs"][path.relative_to(WORK).as_posix()] for path in source_files)
    x = x[E]
    y = labels.flooded.to_numpy()
    score_tables = []
    for saved, detail in original_folds(labels, y, reference, archive=ARCHIVE, model_key="E"):
        name = detail["region"]
        test = labels.region.eq(name)
        train = ~(test | labels.region.isin(reference["fit_exclusions"][name]))
        score_tables.append(saved.assign(score_weighted=predict(x, y, labels, train, test, weighted=True)))
        print(f"{name}: archived E and reran event-balanced E", flush=True)
    for test, train, detail in added_splits(labels, y):
        p = predict(x, y, labels, train, test, weighted=False)
        q = predict(x, y, labels, train, test, weighted=True)
        score_tables.append(pd.DataFrame({"rid": np.flatnonzero(test), "region": detail["region"],
                                          "flood": y[test], "score": p, "score_weighted": q}))
        print(f"{detail['region']}: scored both versions", flush=True)
    points = pd.concat(score_tables, ignore_index=True)
    assert points.rid.is_unique and set(points.region) == set(reference["selection_regions"]) | {
        "Chennai", "Vijayawada", "Cauvery", "Godavari", "Mahanadi"}
    fp = RESULTS / "india_holdout_predictions.csv.gz"
    points.to_csv(fp, index=False)
    cutoffs = {BASELINE: e["cutoff"], SAME_FOLDS: locked_cutoff(points),
               WEIGHTED: locked_cutoff(points.assign(score=points.score_weighted))}
    fitted = predict(x, y, labels, np.ones(len(y), dtype=bool), None, weighted=True)
    model_path = RESULTS / "event_balanced.joblib"
    draft = model_path.with_suffix(".tmp")
    joblib.dump(fitted, draft, compress=3)
    draft.replace(model_path)
    inputs = [*source_files, reference_path, BOUNDARIES, ARCHIVE / "india_holdout_predictions.csv.gz", fp]
    manifest = {"e": e, "cutoffs": cutoffs, "training_rows": len(y),
                "weighting": "Equal total weight per event, divided equally between flood and dry labels in that event.",
                "cutoff_rule": "Maximize equally weighted mean flood F1 on the eight Indian folds. Highest tie wins.",
                "model_sha256": digest(model_path),
                "inputs": {path.relative_to(WORK).as_posix(): digest(path) for path in inputs}}
    temp = RESULTS / "cutoff_lock.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(RESULTS / "cutoff_lock.json")
    print("Locked", cutoffs, flush=True)


def score():
    manifest = json.loads((RESULTS / "cutoff_lock.json").read_text())
    assert manifest["training_rows"] == 150_000
    assert all(digest(WORK / path) == sha for path, sha in manifest["inputs"].items())
    points = pd.read_csv(RESULTS / "india_holdout_predictions.csv.gz", float_precision="round_trip")
    cutoffs = manifest["cutoffs"]
    assert locked_cutoff(points) == cutoffs[SAME_FOLDS]
    assert locked_cutoff(points.assign(score=points.score_weighted)) == cutoffs[WEIGHTED]
    model_path = RESULTS / "event_balanced.joblib"
    assert digest(model_path) == manifest["model_sha256"]
    fitted = joblib.load(model_path)
    assert list(fitted.feature_names_in_) == E
    old = pd.read_csv(E_SCORES, float_precision="round_trip").query("model == 'E'").set_index("site")
    rows = []
    for site, (x, data) in external_tables(ARCHIVE):
        y = data.flood.to_numpy()
        q = fitted.predict_proba(x[E].astype(float))[:, 1]
        data[SAME_FOLDS + "_score"] = data.E_score
        data[WEIGHTED + "_score"] = q
        site_rows = []
        for policy, cutoff in cutoffs.items():
            p = data[policy + "_score"].to_numpy()
            data[policy + "_call"] = (p > cutoff).astype(int)
            m = metrics(y, p, cutoff)
            m["actual_dry"] = len(y) - m["actual_flood"]
            if policy == BASELINE:
                fields = ["accuracy", "roc_auc", "f1", "caught_flood", "false_alarms"]
                np.testing.assert_allclose([m[k] for k in fields], old.loc[site, fields].to_numpy(float),
                                           atol=1e-12, rtol=0)
            site_rows.append(dict(site=site, model=policy, cutoff=cutoff, **m))
        verify_metrics(pd.DataFrame(site_rows), data, {key: {"cutoff": value} for key, value in cutoffs.items()})
        cols = ["rid", "flood", *[f"{key}_{kind}" for key in cutoffs for kind in ("score", "call")]]
        data[cols].to_csv(RESULTS / f"{site}_predictions.csv.gz", index=False)
        print(site, [round(r["accuracy"], 5) for r in site_rows], flush=True)
        rows.extend(site_rows)
    results = pd.DataFrame(rows)
    assert len(results) == len(SITES) * len(cutoffs) and not results.duplicated(["site", "model"]).any()
    temp = OUT.with_suffix(".tmp")
    results.to_csv(temp, index=False)
    temp.replace(OUT)
    print(results.groupby("model")[["accuracy", "roc_auc", "f1", "recall"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    RESULTS.mkdir(exist_ok=True)
    {"lock": lock, "score": score}[parser.parse_args().stage]()
