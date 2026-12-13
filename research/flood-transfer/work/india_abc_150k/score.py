"""Verify India locks before loading test outcomes. Audit all 36 score rows."""
import json
import sys

import joblib
import numpy as np
import pandas as pd

from fit import EXTRA, PRIOR, RESULTS, WORK, check_lock, digest, sample_file
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from locations import NEIGHBORS, NEW_SITES, POINTS, SITES, get_receipt, locations
from run_trial import metrics
from benchmark_locked import load_features

sys.path.insert(0, str(WORK))
from h2_external.run import external_data

EIGHT = WORK / "eight_external_150k/results"
OUT = WORK.parent / "outputs/india_150k_ABC_12_sites.csv"


def models():
    first, second = check_lock("B"), check_lock("C")
    for key in ("fit_exclusions", "cutoff_rule", "selection_regions"):
        assert first[key] == second[key]
    a = first["models"]["baseline"]
    assert a == second["models"]["baseline"]
    return {"A": a, "B": first["models"]["B"], "C": second["models"]["C"]}


def load_test(site):
    if site in NEW_SITES:
        coords, receipt = get_receipt(site)
        record = json.loads((POINTS / f"{site}_features.json").read_text())
        assert record["label_sha256"] == receipt["coordinate_file_sha256"]
        assert record["feature_sha256"] == digest(POINTS / f"{site}.csv")
        x = load_features(site, POINTS)
        y = coords.flood.to_numpy()
        river = sample_file(site, directory=NEIGHBORS, locations=coords)[0]
        saved = pd.read_csv(EIGHT / f"{site}_predictions.csv", float_precision="round_trip")
        np.testing.assert_allclose(coords[["lon", "lat"]], saved[["lon", "lat"]], atol=1e-12, rtol=0)
        reference = saved.score
    else:
        x, y = external_data(site)
        coords = locations(site)
        river = sample_file(site, locations=coords)[0]
        saved = pd.read_csv(PRIOR / f"{site}_predictions.csv.gz", float_precision="round_trip")
        reference = saved.add_score
    more = EXTRA(site, locations=coords)[0]
    assert x.index.equals(more.index) and x.index.equals(river.index)
    np.testing.assert_array_equal(x.index, saved.rid)
    np.testing.assert_array_equal(y, saved.flood)
    table = pd.DataFrame({"rid": saved.rid, "flood": y, "prior_score": reference})
    return x.join(river).join(more).astype(np.float64), table


def audit(sites, fitted, path):
    results = pd.read_csv(path, float_precision="round_trip")
    assert len(results) == 36 and not results.duplicated(["site", "model"]).any()
    prior = pd.read_csv(EIGHT / "all_12_sites.csv", index_col="site")
    for site in sites:
        table = pd.read_csv(RESULTS / f"{site}_predictions.csv.gz", float_precision="round_trip")
        y = table.flood
        assert len(y) == prior.loc[site, "n"] and y.sum() == prior.loc[site, "actual_flood"]
        subset = results.loc[results.site.eq(site)]
        assert set(subset.model) == set(fitted)
        for row in subset.itertuples():
            assert row.cutoff == fitted[row.model]["cutoff"]
            scores = table[row.model + "_score"]
            call = scores > row.cutoff
            np.testing.assert_array_equal(call, table[row.model + "_call"])
            tn, fp, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
            assert (tn, fp, fn, tp) == (row.true_negatives, row.false_alarms, row.missed_flood, row.caught_flood)
            assert row.actual_flood == tp + fn and row.actual_dry == tn + fp and row.n == len(y)
            np.testing.assert_allclose([row.accuracy, row.roc_auc, row.f1],
                                       [accuracy_score(y, call), roc_auc_score(y, scores), f1_score(y, call)],
                                       rtol=0, atol=1e-12)
            if row.model == "A":
                np.testing.assert_allclose([row.accuracy, row.roc_auc, row.f1],
                                           prior.loc[site, ["accuracy", "roc_auc", "f1"]].to_numpy(float),
                                           rtol=0, atol=1e-12)
    print(results.groupby("model")[["accuracy", "roc_auc", "f1", "recall"]].mean().to_string())
    print("Verified 36 comparisons and reproduced baseline point scores.")


def main():
    locked = models()
    all_sites = {site: load_test(site) for site in SITES}
    rows = []
    for key, config in locked.items():
        path = WORK / config["model_path"]
        assert digest(path) == config["model_sha256"] and config["training_rows"] == 150000
        model = joblib.load(path)
        assert list(model.feature_names_in_) == config["columns"]
        threshold = config["cutoff"]
        for site, (x, table) in all_sites.items():
            p = model.predict_proba(x[config["columns"]])[:, 1]
            if key == "A":
                np.testing.assert_allclose(p, table.prior_score, atol=1e-12, rtol=0)
            table[key + "_score"] = p
            table[key + "_call"] = (p > threshold).astype(int)
            y = table.flood.to_numpy()
            record = metrics(y, p, threshold)
            rows.append(dict(site=site, model=key, predictors=len(config["columns"]) - 1,
                             cutoff=threshold, actual_dry=len(y) - int(y.sum()), **record))
            print(key, site, round(record["accuracy"], 5), flush=True)
        del model
    for site, (_, table) in all_sites.items():
        table.drop(columns="prior_score").to_csv(RESULTS / f"{site}_predictions.csv.gz", index=False)
    frame = pd.DataFrame(rows)
    frame["site"] = pd.Categorical(frame.site, categories=SITES, ordered=True)
    frame = frame.sort_values(["site", "model"])
    fields = ["site", "model", "predictors", "cutoff", "accuracy", "roc_auc", "f1", "caught_flood",
              "actual_flood", "false_alarms", "actual_dry", "missed_flood", "true_negatives",
              "n", "recall", "balanced_accuracy"]
    tmp = RESULTS / "external_scores.tmp"
    frame[fields].to_csv(tmp, index=False)
    audit(SITES, locked, tmp)
    tmp.replace(OUT)


if __name__ == "__main__":
    main()
