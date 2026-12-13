"""Lock a weighted average of the original A and E Extra Trees scores in India."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REFERENCE = WORK / "india_def_150k/results"
OUT = WORK.parent / "outputs/india_150k_AE_blend_4_sites.csv"
LOCK = HERE / "india_blend_lock.json"
SITES = ("laos", "yeoju", "england", "sao_paulo")
PERCENT_A = range(10, 100, 10)
MODELS = ("A", "E", "Blend")

sys.path.insert(0, str(REFERENCE.parent))
from run_def import OUT as REFERENCE_SCORES, SAMPLERS, digest, load_test, locations, metrics
from no_annual_rain import verify_metrics
from run_trial import CUTOFFS, load_150k
from sklearn.metrics import roc_auc_score
import joblib
import numpy as np
import pandas as pd


def combine(a, e, a_percent):
    return (a_percent / 100) * a + ((100 - a_percent) / 100) * e


def write_csv(frame, path):
    draft = path.with_suffix(".tmp")
    frame.to_csv(draft, index=False, compression="gzip" if path.suffix == ".gz" else None)
    draft.replace(path)


def india_points():
    parent_path = REFERENCE / "india_model_lock.json"
    parent = json.loads(parent_path.read_text())
    models = {key: parent["models"][stored] for key, stored in (("A", "baseline"), ("E", "E"))}
    evidence = {WORK / path: value for path, value in parent["inputs"].items()}
    assert all(digest(path) == value for path, value in evidence.items())
    for model in models.values():
        path = WORK / model["model_path"]
        assert model["training_rows"] == 150_000 and digest(path) == model["model_sha256"]
        evidence[path] = model["model_sha256"]

    x, roster, sources, _, _ = load_150k(write_roster=False)
    assert len(roster) == len(x) == 150_000 and x.index.equals(roster.index)
    assert all(path in evidence for path in sources)
    points_path = REFERENCE / "india_holdout_predictions.csv.gz"
    stored_path = REFERENCE / "india_holdout_scores.csv"
    points = pd.read_csv(points_path, float_precision="round_trip")
    saved_scores = pd.read_csv(stored_path, float_precision="round_trip").set_index(["model_key", "region"])
    splits = []
    for name in parent["selection_regions"]:
        test = roster.region.eq(name)
        train = ~(test | roster.region.isin(parent["fit_exclusions"][name]))
        rid = roster.index[test]
        y = roster.loc[test, "flooded"].to_numpy()
        fold = pd.DataFrame({"rid": rid, "region": name, "flood": y})
        for key, stored in (("A", "baseline"), ("E", "E")):
            saved = points.loc[points.model_key.eq(stored) & points.region.eq(name)]
            np.testing.assert_array_equal(saved.rid, rid)
            np.testing.assert_array_equal(saved.flood, y)
            assert train.sum() == saved_scores.loc[(stored, name), "training_rows"]
            fold[key + "_score"] = saved.score.to_numpy()
            computed = metrics(y, fold[key + "_score"].to_numpy(), models[key]["cutoff"])
            np.testing.assert_allclose(list(computed.values()), saved_scores.loc[(stored, name), list(computed)].to_numpy(float),
                                       rtol=0, atol=1e-12)
        splits.append((name, int(train.sum()), fold))
    evidence.update({path: digest(path) for path in (parent_path, points_path, stored_path)})
    return models, splits, evidence


def lock():
    models, splits, evidence = india_points()
    trials = []
    for percent in (0, *PERCENT_A, 100):
        fold_aucs, fold_f1 = [], []
        for _, _, fold in splits:
            y = fold.flood.to_numpy(dtype=bool)
            p = combine(fold.A_score.to_numpy(), fold.E_score.to_numpy(), percent)
            fold_aucs.append(roc_auc_score(y, p))
            tp = (p[y, None] > CUTOFFS).sum(axis=0)
            fp = (p[~y, None] > CUTOFFS).sum(axis=0)
            fold_f1.append(2 * tp / (tp + fp + int(y.sum())))
        f1 = np.mean(fold_f1, axis=0)
        index = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
        trials.append({"percent_A": percent, "percent_E": 100 - percent, "mean_roc_auc": float(np.mean(fold_aucs)),
                       "best_mean_f1": float(f1[index]), "cutoff": float(CUTOFFS[index])})

    eligible = [trial for trial in trials if trial["percent_A"] in PERCENT_A]
    selected = max(eligible, key=lambda row: (round(row["mean_roc_auc"], 12), round(row["best_mean_f1"], 12),
                                              -abs(row["percent_A"] - 50), row["percent_A"]))
    weights_path = HERE / "india_weight_search.csv"
    write_csv(pd.DataFrame(trials), weights_path)

    records = []
    for name, train_count, fold in splits:
        y = fold.flood.to_numpy()
        scores = {key: fold[key + "_score"].to_numpy() for key in ("A", "E")}
        scores["Blend"] = combine(scores["A"], scores["E"], selected["percent_A"])
        for key, score in scores.items():
            cutoff = ({"Blend": selected} | models)[key]["cutoff"]
            records.append(dict(region=name, model=key, train_rows=train_count, cutoff=cutoff,
                                **metrics(y, score, cutoff)))
    holdouts_path = HERE / "india_holdout_scores.csv"
    write_csv(pd.DataFrame(records), holdouts_path)
    evidence.update({path: digest(path) for path in (weights_path, holdouts_path)})

    manifest = dict(
        data="Original 150,000-row Indian cohort for A and E, with original held-out scores for both base models.",
        holds={name: len(fold) for name, _, fold in splits},
        weight_rule="Among 10%-90% A in 10-point steps, maximize mean ROC-AUC across the three India holdouts. "
                    "Break ties by F1, then nearest 50%, then larger A weight. Endpoints are controls.",
        cutoff_rule="Maximize mean flood F1 across the same India holdouts on the original cutoff grid. "
                    "Higher cutoff breaks ties. Predict flood when weighted score > cutoff.",
        cutoff_grid={"first": float(CUTOFFS[0]), "last": float(CUTOFFS[-1]), "step": 0.01},
        base_models=models, blend=selected,
        inputs={path.relative_to(WORK).as_posix(): value for path, value in evidence.items()},
    )
    draft = LOCK.with_suffix(".tmp")
    draft.write_text(json.dumps(manifest, indent=2) + "\n")
    draft.replace(LOCK)
    print("India settings locked.", selected, flush=True)
    print(pd.DataFrame(trials).to_string(index=False), flush=True)


def score():
    settings = json.loads(LOCK.read_text())
    assert all(digest(WORK / path) == expected for path, expected in settings["inputs"].items())
    models, blend = settings["base_models"], settings["blend"]
    score_config = models | {"Blend": blend}
    controls = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").set_index(["site", "model"])
    results = []
    evaluation = {}
    for site in SITES:
        x, points = load_test(site)
        coords = locations(site)
        for sampler in SAMPLERS.values():
            subset, _, _ = sampler(site, locations=coords)
            assert subset.index.equals(x.index)
            x = x.join(subset)
        archived = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", float_precision="round_trip")
        np.testing.assert_array_equal(points.rid, archived.rid)
        np.testing.assert_array_equal(points.flood, archived.flood)
        evaluation[site] = (x, points, archived)

    for key, config in models.items():
        fitted = joblib.load(WORK / config["model_path"])
        assert list(fitted.feature_names_in_) == config["columns"]
        fitted.set_params(extratreesclassifier__n_jobs=4)
        for site, (x, points, archived) in evaluation.items():
            p = fitted.predict_proba(x[config["columns"]].astype(float))[:, 1]
            np.testing.assert_allclose(p, archived[key + "_score"], atol=1e-12, rtol=0)
            points[key + "_score"] = archived[key + "_score"]
        del fitted
        print("Reproduced archived scores for", key, "on all four sites.", flush=True)

    for site, (_, points, archived) in evaluation.items():
        truth = points.flood.to_numpy()
        points["Blend_score"] = combine(points.A_score.to_numpy(), points.E_score.to_numpy(), blend["percent_A"])
        records = []
        for key in MODELS:
            p = points[key + "_score"].to_numpy()
            cutoff = score_config[key]["cutoff"]
            points[key + "_call"] = (p > cutoff).astype(int)
            measured = metrics(truth, p, cutoff)
            if key in models:
                np.testing.assert_allclose(list(measured.values()), controls.loc[(site, key), list(measured)].to_numpy(float),
                                           rtol=0, atol=1e-12)
                np.testing.assert_array_equal(points[key + "_call"], archived[key + "_call"])
            records.append(dict(site=site, model=key, cutoff=cutoff, actual_dry=int((truth == 0).sum()), **measured))
        table = pd.DataFrame(records)
        verify_metrics(table, points, score_config)
        write_csv(points.drop(columns="prior_score"), HERE / f"{site}_predictions.csv.gz")
        results.append(table)
    result = pd.concat(results, ignore_index=True)
    assert len(result) == 12 and not result.duplicated(["site", "model"]).any()
    write_csv(result, OUT)
    print(result.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "f1", "recall"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    {"lock": lock, "score": score}[parser.parse_args().stage]()
