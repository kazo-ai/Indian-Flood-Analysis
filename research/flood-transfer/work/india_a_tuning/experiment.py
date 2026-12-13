"""Compare eight Extra Trees settings on the original A cohort and India folds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
RESULTS = HERE / "results"
REFERENCE = WORK / "india_def_150k/results"
DESIGN = RESULTS / "india_tuning_design.json"
LOCK = RESULTS / "india_model_lock.json"
CHALLENGER_LOCK = RESULTS / "india_challenger_lock.json"
RANKING = RESULTS / "india_tuning_ranking.csv"
FOLD_METRICS = RESULTS / "india_fold_metrics.csv"
OUT = WORK.parent / "outputs/india_150k_A_tuned_4_sites.csv"
SITES = ("laos", "yeoju", "england", "sao_paulo")
LEAVES = (1, 5, 10, 20)
FEATURE_FRACTIONS = {"sqrt": "sqrt", "half": .5}
PARAMETERS = {
    f"leaf{leaf}_{name}": {"min_samples_leaf": leaf, "max_features": value}
    for leaf, (name, value) in itertools.product(LEAVES, FEATURE_FRACTIONS.items())
}
BASE_KEY = "leaf1_sqrt"
TUNED = "A_tuned"
BASE_CUTOFF = .24
VALIDATION = REFERENCE / "india_cutoffs"
ARCHIVED_FOLDS = VALIDATION / "india_fold_predictions.csv.gz"
FOLD_AUDIT = VALIDATION / "fold_audit.csv"
PRIOR_LOCK = VALIDATION / "india_cutoff_lock.json"

sys.path.insert(0, str(REFERENCE.parent))
from run_def import BASE, OUT as REFERENCE_SCORES, PRIOR, digest, load_test, metrics, sample_file
from india_cutoffs import added_splits
from no_annual_rain import verify_metrics
from run_trial import CUTOFFS, estimator, load_150k
import joblib
import numpy as np
import pandas as pd
import sklearn


def write_csv(frame, path, *, index=False):
    draft = path.with_suffix(".tmp")
    frame.to_csv(draft, index=index, compression="gzip" if path.suffix == ".gz" else None)
    draft.replace(path)


def write_json(manifest, path):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(manifest, indent=2) + "\n")
    draft.replace(path)


def prepare():
    assert sklearn.__version__ == "1.8.0"
    a_lock = REFERENCE / "india_model_lock.json"
    parent = json.loads(a_lock.read_text())
    base_model = parent["models"]["baseline"]
    assert base_model["columns"] == BASE
    assert base_model["training_rows"] == 150_000 and base_model["cutoff"] == BASE_CUTOFF
    model_path = WORK / base_model["model_path"]
    previous = json.loads(PRIOR_LOCK.read_text())
    prior = json.loads((PRIOR / "india_model_lock.json").read_text())
    assert prior["selection_regions"] == parent["selection_regions"]
    assert prior["fit_exclusions"] == parent["fit_exclusions"]
    assert base_model["model_sha256"] == previous["model"]["model_sha256"] == digest(model_path)
    assert all(digest(WORK / path) == sha for path, sha in previous["files"].items())

    x, roster, sources, _, _ = load_150k(write_roster=False)
    extra, coords, extra_files = sample_file("india")
    sources.extend(extra_files)
    assert len(x) == len(roster) == 150_000 and x.index.equals(roster.index) and x.index.equals(extra.index)
    np.testing.assert_allclose(roster[["lon", "lat"]], coords, rtol=0, atol=1e-12)
    assert all(digest(path) == parent["inputs"][path.relative_to(WORK).as_posix()] for path in sources)
    x, y = x.join(extra)[BASE].astype(float), roster.flooded.to_numpy()

    original = {}
    for region in parent["selection_regions"]:
        test = roster.region.eq(region)
        original[region] = (test.to_numpy(), (~(test | roster.region.isin(parent["fit_exclusions"][region]))).to_numpy())
    folds = original | {detail["region"]: (test, train) for test, train, detail in added_splits(roster, y)}
    audit = pd.read_csv(FOLD_AUDIT).set_index("region")
    baseline = pd.read_csv(ARCHIVED_FOLDS, float_precision="round_trip")
    assert list(folds) == baseline.region.unique().tolist() == audit.index.tolist() and len(folds) == 8
    assert baseline.rid.is_unique
    for name, (test, train) in folds.items():
        held = baseline.loc[baseline.region.eq(name)]
        assert not (test & train).any() and train.sum() == audit.loc[name, "train_rows"]
        assert test.sum() == audit.loc[name, "test_rows"]
        np.testing.assert_array_equal(np.flatnonzero(test), held.rid)
        np.testing.assert_array_equal(y[test], held.flood)

    evidence = {path.relative_to(WORK).as_posix(): digest(path) for path in [a_lock, PRIOR_LOCK, model_path, *sources]}
    evidence.update(previous["files"])
    design = dict(training_rows=len(y), predictors=BASE, fold_rows=audit.test_rows.to_dict(),
                  candidate_parameters=PARAMETERS, components={"n_estimators": 400, "seed": 42,
                                                               "class_weight": "balanced", "bootstrap": False},
                  sklearn=sklearn.__version__, baseline_cutoff=BASE_CUTOFF,
                  cutoff_policy="Maximize mean India fold balanced accuracy subject to mean flood recall at least as high "
                                "as original A at 0.24. Break ties by mean flood F1 then higher cutoff.",
                  model_policy="Rank by mean balanced accuracy at each candidate's India cutoff, then mean ROC-AUC, "
                               "then flood F1, then the listed candidate order.",
                  inputs=evidence)
    return x, y, folds, baseline, base_model, design


def create_estimator(parameters, workers):
    model = estimator(15, leaf=parameters["min_samples_leaf"], columns=BASE)
    model.set_params(extratreesclassifier__max_features=parameters["max_features"],
                     extratreesclassifier__n_jobs=workers)
    return model


def fit_fold(key, name, x, y, masks):
    path = RESULTS / "fold_predictions" / f"{key}_{name}.csv.gz"
    test, train = masks
    ids = np.flatnonzero(test)
    if path.exists():
        frame = pd.read_csv(path, float_precision="round_trip")
        np.testing.assert_array_equal(frame.rid, ids)
        np.testing.assert_array_equal(frame.flood, y[test])
        assert frame.region.eq(name).all() and frame.score.between(0, 1).all()
        return frame
    model = create_estimator(PARAMETERS[key], workers=4).fit(x.loc[train], y[train])
    score = model.predict_proba(x.loc[test])[:, 1]
    frame = pd.DataFrame(dict(rid=ids, region=name, flood=y[test], score=score))
    write_csv(frame, path)
    return frame


def find_cutoff(points, recall_floor):
    f1, balanced, recall = [], [], []
    for _, fold in points.groupby("region", sort=False):
        flooded = fold.flood.to_numpy(dtype=bool)
        p = fold.score.to_numpy()
        tp = (p[flooded, None] > CUTOFFS).sum(axis=0)
        fp = (p[~flooded, None] > CUTOFFS).sum(axis=0)
        tpr = tp / flooded.sum()
        tn_rate = 1 - fp / (~flooded).sum()
        f1.append(2 * tp / (flooded.sum() + tp + fp))
        balanced.append((tpr + tn_rate) / 2)
        recall.append(tpr)
    sweep = pd.DataFrame(dict(cutoff=CUTOFFS, mean_balanced_accuracy=np.mean(balanced, axis=0),
                              mean_f1=np.mean(f1, axis=0), mean_recall=np.mean(recall, axis=0)))
    feasible = sweep.loc[sweep.mean_recall.ge(recall_floor - 1e-12)]
    if feasible.empty:
        raise ValueError("A tuning candidate has no cutoff meeting the original A recall floor on the search grid.")
    ordered = feasible.assign(rounded_balanced=feasible.mean_balanced_accuracy.round(12),
                              rounded_f1=feasible.mean_f1.round(12))
    return float(ordered.sort_values(["rounded_balanced", "rounded_f1", "cutoff"]).iloc[-1].cutoff)


def compare_heldout(key, points, cutoff):
    metrics_by_fold = []
    for name, fold in points.groupby("region", sort=False):
        y, score = fold.flood.to_numpy(), fold.score.to_numpy()
        metrics_by_fold.append(dict(candidate=key, region=name, cutoff=cutoff, **metrics(y, score, cutoff)))
    table = pd.DataFrame(metrics_by_fold)
    averages = table[["accuracy", "balanced_accuracy", "roc_auc", "f1", "recall"]].mean()
    result = {"candidate": key, "cutoff": cutoff, **{f"mean_{k}": v for k, v in averages.to_dict().items()}}
    result.update(worst_fold_balanced_accuracy=float(table.balanced_accuracy.min()),
                  floods_caught=int(table.caught_flood.sum()), false_alarms=int(table.false_alarms.sum()))
    return result, table


def lock():
    x, y, folds, baseline, base_model, design = prepare()
    (RESULTS / "fold_predictions").mkdir(parents=True, exist_ok=True)
    if DESIGN.exists():
        assert json.loads(DESIGN.read_text()) == design
    else:
        write_json(design, DESIGN)
    untouched, original_by_fold = compare_heldout("original_A", baseline, BASE_CUTOFF)
    recall_floor = untouched["mean_recall"]
    print("Eight India-only folds with", len(baseline), "held-out rows.", flush=True)
    print(f"Original A at 0.24. Mean balanced accuracy {untouched['mean_balanced_accuracy']:.4f}, "
          f"mean flood recall {recall_floor:.4f}.", flush=True)

    metrics_tables = [original_by_fold]
    summaries = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for key, parameters in PARAMETERS.items():
            if key == BASE_KEY:
                points = baseline
            else:
                tasks = [pool.submit(fit_fold, key, name, x, y, masks) for name, masks in folds.items()]
                parts = [job.result() for job in as_completed(tasks)]
                by_name = {part.region.iloc[0]: part for part in parts}
                points = pd.concat([by_name[name] for name in folds], ignore_index=True)
            assert points.rid.is_unique and points.region.unique().tolist() == list(folds)
            cutoff = find_cutoff(points, recall_floor)
            record, fold_table = compare_heldout(key, points, cutoff)
            record.update(parameters)
            summaries.append(record)
            metrics_tables.append(fold_table)
            print(key, f"cutoff {cutoff:.2f} · mean balanced accuracy {record['mean_balanced_accuracy']:.4%} "
                  f"· mean ROC-AUC {record['mean_roc_auc']:.5f}", flush=True)
    ranking = pd.DataFrame(summaries)
    by = ["mean_balanced_accuracy", "mean_roc_auc", "mean_f1"]
    ranking = ranking.round({column: 12 for column in by}).sort_values(by, ascending=False, kind="stable")
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    winner = ranking.iloc[0]
    cutoff = float(winner.cutoff)
    key = winner.candidate
    print(f"India selected {key}, cutoff {cutoff:.2f}.", flush=True)
    write_csv(ranking, RANKING)
    write_csv(pd.concat(metrics_tables, ignore_index=True), FOLD_METRICS)
    if key == BASE_KEY:
        model_path = WORK / base_model["model_path"]
    else:
        model_path = RESULTS / "A_tuned.joblib"
        draft = model_path.with_suffix(".tmp")
        fitted = create_estimator(PARAMETERS[key], workers=6).fit(x, y)
        joblib.dump(fitted, draft, compress=3)
        draft.replace(model_path)

    manifest = dict(
        training_rows=len(y), predictors=BASE, baseline=base_model, india_mean_recall_floor=recall_floor,
        selected=winner.to_dict(), final_model={"cutoff": cutoff, "path": model_path.relative_to(WORK).as_posix(),
                                               "sha256": digest(model_path), "parameters": PARAMETERS[key]},
        inputs={p.relative_to(WORK).as_posix(): digest(p) for p in [DESIGN, RANKING, FOLD_METRICS]},
    )
    write_json(manifest, LOCK)


def lock_challenger():
    """If A wins, select the highest-ranked changed configuration for comparison."""
    winner = json.loads(LOCK.read_text())
    assert winner["selected"]["candidate"] == BASE_KEY
    assert all(digest(WORK / file) == sha for file, sha in winner["inputs"].items())
    ranking = pd.read_csv(RANKING, float_precision="round_trip")
    selected = ranking.loc[ranking.candidate.ne(BASE_KEY)].iloc[0]
    key = selected.candidate
    x, y, _, _, _, design = prepare()
    assert design == json.loads(DESIGN.read_text())
    print(f"The original settings won in India. Refitting the best changed configuration, {key}, for comparison.",
          flush=True)
    path = RESULTS / "A_challenger.joblib"
    draft = path.with_suffix(".tmp")
    fitted = create_estimator(PARAMETERS[key], workers=6).fit(x, y)
    joblib.dump(fitted, draft, compress=3)
    draft.replace(path)
    winner["selected"] = selected.to_dict()
    winner["final_model"] = {"cutoff": float(selected.cutoff), "path": path.relative_to(WORK).as_posix(),
                             "sha256": digest(path), "parameters": PARAMETERS[key]}
    winner["inputs"][LOCK.relative_to(WORK).as_posix()] = digest(LOCK)
    write_json(winner, CHALLENGER_LOCK)


def score(*, challenger=False):
    config = json.loads((CHALLENGER_LOCK if challenger else LOCK).read_text())
    assert all(digest(WORK / file) == sha for file, sha in config["inputs"].items())
    design = json.loads(DESIGN.read_text())
    assert all(digest(WORK / file) == sha for file, sha in design["inputs"].items())
    selected = config["final_model"]
    path = WORK / selected["path"]
    assert digest(path) == selected["sha256"]
    frozen = joblib.load(path)
    assert list(frozen.feature_names_in_) == config["predictors"]
    settings = frozen.named_steps["extratreesclassifier"].get_params()
    assert all(settings[key] == value for key, value in selected["parameters"].items())

    baseline = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'A'").set_index("site")
    model_configs = {"A": config["baseline"], TUNED: selected}
    tables = []
    for site in SITES:
        x, test = load_test(site)
        archived = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", index_col="rid",
                               usecols=["rid", "flood", "A_score", "A_call"], float_precision="round_trip")
        assert archived.index.equals(x.index)
        np.testing.assert_array_equal(archived.flood, test.flood)
        np.testing.assert_allclose(archived.A_score, test.prior_score, rtol=0, atol=1e-12)
        probability = frozen.predict_proba(x[BASE].astype(float))[:, 1]
        if config["selected"]["candidate"] == BASE_KEY:
            np.testing.assert_allclose(probability, archived.A_score, rtol=0, atol=1e-12)
            probability = archived.A_score.to_numpy()
        archived[TUNED + "_score"] = probability
        archived[TUNED + "_call"] = (probability > selected["cutoff"]).astype(int)
        archived["distance_to_river"] = x.distance_to_river
        records = []
        y = archived.flood.to_numpy()
        for key, settings in model_configs.items():
            result = metrics(y, archived[key + "_score"].to_numpy(), settings["cutoff"])
            if key == "A":
                np.testing.assert_allclose(list(result.values()), baseline.loc[site, list(result)].to_numpy(float),
                                           rtol=0, atol=1e-12)
            records.append(dict(site=site, model=key, cutoff=settings["cutoff"], actual_dry=int((y == 0).sum()), **result))
        table = pd.DataFrame(records)
        verify_metrics(table, archived, model_configs)
        write_csv(archived, RESULTS / f"{site}_predictions.csv.gz", index=True)
        tables.append(table)
        print(site, table[["model", "accuracy", "roc_auc", "f1", "caught_flood", "false_alarms"]].to_string(index=False),
              flush=True)
    result = pd.concat(tables, ignore_index=True)
    assert len(result) == 8 and not result.duplicated(["site", "model"]).any()
    write_csv(result, OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "score"))
    cli.add_argument("--challenger", action="store_true")
    args = cli.parse_args()
    if args.stage == "lock":
        (lock_challenger if args.challenger else lock)()
    else:
        score(challenger=args.challenger)
