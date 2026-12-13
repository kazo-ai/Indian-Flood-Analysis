"""Compare the expanded India Extra Trees models with and without recent rain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from sample import FEATURE, HERE, SAMPLES, WORK, digest

EXPANSION = WORK / "india_basin_expansion"
RESULTS = HERE / "results"
LOCK = RESULTS / "india_model_lock.json"
NAMES = {"baseline": "15 predictors", "recent": "15 + recent 3-day rainfall"}
DATES_AVAILABLE = {"sylhet": "sylhet_2022"}
DATE_GAPS = {
    "laos": "Published point inventory combines historical sources without a date column.",
    "yangon": "Table S1 has binary historical labels without an event date.",
    "yeoju": "Inventory polygons have years 2006 and 2013. Exact flood dates are unavailable in the label archive.",
}

sys.path.insert(0, str(EXPANSION))
from run import CUTOFFS, GROUPS, ORIGINAL_REGIONS, PLACES, all_thresholds, estimator, india_data, metrics


def sampled(site):
    path = SAMPLES / f"{site}.csv"
    manifest_path = SAMPLES / f"{site}.json"
    meta = json.loads(manifest_path.read_text())
    assert digest(path) == meta["feature_sha256"]
    for source in meta["anchor_sources"]:
        assert digest(WORK / source["path"]) == source["sha256"]
    assert all(digest(WORK / p) == sha for p, sha in meta["sampling_rosters"].items())
    table = pd.read_csv(path, index_col="rid", float_precision="round_trip")
    assert table.index.equals(pd.RangeIndex(len(table)))
    assert table[FEATURE].dropna().ge(0).all() and np.isfinite(table[FEATURE].dropna()).all()
    return table


def rainfall_model():
    model = estimator(15, leaf=1)
    encoder = model.steps[0][1]
    (name, imputer, columns), *categories = encoder.transformers
    encoder.set_params(transformers=[(name, imputer, [*columns, FEATURE]), *categories])
    return model


def training():
    x, labels, inputs, _ = india_data(write_roster=False)
    temporal = sampled("india")
    assert x.index.equals(temporal.index) and labels.event.equals(temporal.event)
    x[FEATURE] = temporal[FEATURE]
    y = labels.flooded.to_numpy()
    regions = sorted(labels.region.unique())
    old_regions = set(ORIGINAL_REGIONS.values())
    rainfall_features = [*GROUPS[15], FEATURE]
    static_holdouts = EXPANSION / "results/india_holdout_predictions.csv.gz"
    prior = pd.read_csv(static_holdouts, float_precision="round_trip")
    prior = prior.loc[prior.model_key.eq("expanded")].sort_values("rid")
    assert np.array_equal(prior.rid, x.index) and np.array_equal(prior.flooded, y)
    assert np.array_equal(prior.event, labels.event) and np.array_equal(prior.region, labels.region)
    source_paths = [*inputs, static_holdouts, SAMPLES / "india.csv", SAMPLES / "india.json"]
    holdout_predictions, holdout_metrics, search, settings = [], [], [], {}
    for key, name in NAMES.items():
        folds = {}
        added = key == "recent"
        features = rainfall_features if added else GROUPS[15]
        for region in regions:
            hold = labels.region.eq(region).to_numpy()
            if added:
                model = rainfall_model().fit(x.loc[~hold, features], y[~hold])
                p = model.predict_proba(x.loc[hold, features])[:, 1]
            else:
                p = prior.score.to_numpy()[hold]
            folds[region] = (hold, p)
            print(f"{name}: scored the {region} holdout.", flush=True)
        f1 = np.mean([all_thresholds(y[folds[r][0]], folds[r][1]) for r in sorted(old_regions)], axis=0)
        best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
        cutoff = float(CUTOFFS[best])
        search.extend(dict(model_key=key, cutoff=candidate, mean_region_f1=value)
                      for candidate, value in zip(CUTOFFS, f1))
        for region, (hold, p) in folds.items():
            holdout_metrics.append(dict(model_key=key, region=region, cutoff_selection=region in old_regions,
                                        cutoff=cutoff, **metrics(y[hold], p, cutoff)))
            holdout_predictions.append(pd.DataFrame(dict(rid=np.flatnonzero(hold), model_key=key, region=region,
                                                         flood=y[hold], score=p)))
        final = rainfall_model() if added else estimator(15, leaf=1)
        final.fit(x[features], y)
        path = RESULTS / f"{key}.joblib"
        tmp = path.with_suffix(".tmp")
        joblib.dump(final, tmp, compress=3)
        tmp.replace(path)
        settings[key] = dict(name=name, cutoff=cutoff, features=features, model_sha256=digest(path),
                             india_selection_mean_flood_f1=float(f1[best]))
        if not added:
            previous_lock = json.loads((EXPANSION / "results/india_model_lock.json").read_text())
            assert cutoff == previous_lock["models"]["expanded"]["cutoff"]
        print(f"{name}: refit on {len(x):,} India rows, cutoff {cutoff:.2f}.", flush=True)

    pd.DataFrame(search).to_csv(RESULTS / "india_cutoff_search.csv", index=False)
    pd.DataFrame(holdout_metrics).to_csv(RESULTS / "india_holdout_scores.csv", index=False)
    pd.concat(holdout_predictions, ignore_index=True).to_csv(RESULTS / "india_holdout_predictions.csv.gz", index=False)
    settings = {
        "training_rows": len(x), "models": settings, "selection_regions": sorted(old_regions),
        "rule": "Select mean flood F1 across original Assam, Bihar and Kerala region holdouts. "
                "Assam holds out both years. Higher threshold wins ties. Flood score is strictly above cutoff.",
        "india_sources_sha256": {p.relative_to(WORK).as_posix(): digest(p) for p in source_paths},
    }
    tmp = LOCK.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, indent=2) + "\n")
    tmp.replace(LOCK)
    print(f"India lock checksum {digest(LOCK)}", flush=True)


def external():
    lock = json.loads(LOCK.read_text())
    assert all(digest(WORK / p) == value for p, value in lock["india_sources_sha256"].items())
    models = {}
    for key, info in lock["models"].items():
        path = RESULTS / f"{key}.joblib"
        assert digest(path) == info["model_sha256"]
        models[key] = joblib.load(path)
    sys.path.insert(0, str(WORK))
    from h2_external.run import external_data

    rows = []
    for region in PLACES:
        x, y = external_data(region)
        pred = pd.DataFrame(dict(rid=x.index, flood=y))
        for key, model in models.items():
            info = lock["models"][key]
            row = dict(region=region, model_key=key, model=info["name"], cutoff=info["cutoff"],
                       cutoff_policy="india_locked", n=len(y), actual_flood=int(y.sum()))
            if key == "recent":
                if region not in DATES_AVAILABLE:
                    rows.append(dict(**row, status="date_unavailable", reason=DATE_GAPS[region]))
                    print(region, DATE_GAPS[region], flush=True)
                    continue
                rain = sampled(region)
                assert rain.index.equals(x.index) and rain.event.eq(DATES_AVAILABLE[region]).all()
                x[FEATURE] = rain[FEATURE]
            p = model.predict_proba(x[info["features"]])[:, 1]
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            pred[f"{key}_score"] = p
            pred[f"{key}_flood_call"] = (p > info["cutoff"]).astype(int)
            row.update(metrics(y, p, info["cutoff"]))
            rows.append(dict(**row, status="scored"))
            print(rows[-1], flush=True)
            if key == "recent":
                common = lock["models"]["baseline"]["cutoff"]
                row.update(cutoff_policy="common_baseline", cutoff=common, **metrics(y, p, common))
                rows.append(dict(**row, status="scored"))
        original = pd.read_csv(EXPANSION / f"results/{region}_predictions.csv.gz", float_precision="round_trip")
        assert np.array_equal(original.rid, pred.rid) and np.array_equal(original.flood, y)
        np.testing.assert_allclose(pred.baseline_score, original.expanded_score, atol=1e-12, rtol=0)
        pred.to_csv(RESULTS / f"{region}_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    RESULTS.mkdir(exist_ok=True)
    {"lock": training, "score": external}[parser.parse_args().stage]()
