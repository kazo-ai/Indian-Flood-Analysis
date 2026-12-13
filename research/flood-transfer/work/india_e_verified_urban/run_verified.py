"""Compare E after replacing weak Chennai labels and adding checked Indian city events."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import joblib
import numpy as np
import pandas as pd

from cohorts import EVENTS, HERE, PREVIOUS, SAMPLES, SOURCE
from experiment import (
    BASE, BOUNDARIES, N_ROWS, OUT as PRIOR_SCORES, REFERENCE, SITES, WORK, data_for_india,
    digest, estimator, fold_plan, locked_cutoff, metrics, revised_training,
)
from aspect_curvature import score_variants

RESULTS = HERE / "results"
OUT = WORK.parent / "outputs/india_150k_E_verified_urban_10_sites.csv"
KEY = "E_verified_urban"
EARLIER = PREVIOUS / "results"
ADDITIONS = ("chennai_2023_checked", "delhi_2023_checked", "patna_2019_checked", "ahmedabad_2024_checked")
RETAINED = ("hyderabad_2020_urban", "vadodara_2024_urban")
CITY_GROUPS = {"Hyderabad": ("Hyderabad",), "Gujarat 2024": ("Vadodara", "Ahmedabad"), "Delhi": ("Delhi",)}


def cohorts():
    additions = {}
    for key in (*RETAINED, *ADDITIONS):
        folder = PREVIOUS if key in RETAINED else HERE
        path = folder / "samples" / f"{key}_labels.csv"
        data = pd.read_csv(path, index_col="rid")
        assert len(data) >= 50 and data.flooded.sum() * 2 == len(data)
        if key in ADDITIONS:
            definition = json.loads(path.with_suffix(".json").read_text())
            assert data.region.eq(EVENTS[key][0]).all()
            assert definition["label_sha256"] == digest(path)
            assert all(digest(WORK / f) == h for f, h in definition["evidence"].items())
        additions[key] = (data, path, folder / "existing")
    assert "chennai_2023_urban" not in additions
    assert not pd.concat([r[0] for r in additions.values()])[["lon", "lat"]].duplicated().any()
    return additions


def holdout(name, masks, x, y, labels, revised):
    test, allowed = masks
    train = allowed & revised
    assert not (test & train).any()
    fit = estimator(15, leaf=1, columns=BASE)
    fit.set_params(extratreesclassifier__n_jobs=4)
    fit.fit(x.loc[train], y[train])
    p = fit.predict_proba(x.loc[test])[:, 1]
    table = pd.DataFrame(dict(rid=np.flatnonzero(test), region=name, flood=y[test], score=p))
    audit = dict(region=name, train_rows=int(train.sum()), test_rows=len(table),
                 floods=int(y[test].sum()), test_events=", ".join(sorted(labels.loc[test, "event"].unique())))
    print(name, audit["train_rows"], "fit rows and", len(p), "held-out rows", flush=True)
    return table, audit


def train():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    rosters = cohorts()
    x, labels, files, ref = data_for_india(cohorts=rosters)
    y = labels.flooded.to_numpy()
    folds = fold_plan(labels, y, ref, city_groups=CITY_GROUPS, original_urban_groups={"Bihar": ("Patna",)})
    changes = RESULTS / "training_changes.csv"
    _, revised = revised_training(labels, folds, output=changes)
    assert int(revised.sum()) == N_ROWS == 150_000
    assert labels.loc[revised & labels.event.str.endswith("checked", na=False)].flooded.nunique() == 2
    assert "chennai_2023_urban" not in set(labels.event)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [workers.submit(holdout, name, masks, x, y, labels, revised) for name, masks in folds.items()]
        scored = [job.result() for job in pending]
    india = pd.concat([item[0] for item in scored], ignore_index=True)
    assert len(folds) == 11 and india.rid.is_unique
    cutoff = locked_cutoff(india)
    scores = [dict(**audit, cutoff=cutoff, **{k: v for k, v in metrics(
        table.flood.to_numpy(), table.score.to_numpy(), cutoff).items() if k in {"accuracy", "roc_auc", "f1"}})
              for table, audit in scored]
    audit_path = RESULTS / "india_holdout_scores.csv"
    pd.DataFrame(scores).to_csv(audit_path, index=False)
    point_path = RESULTS / "india_holdout_predictions.csv.gz"
    india.to_csv(point_path, index=False)
    fitted = estimator(15, leaf=1, columns=BASE).fit(x.loc[revised], y[revised])
    model = RESULTS / f"{KEY}.joblib"
    draft = model.with_suffix(".tmp")
    joblib.dump(fitted, draft, compress=3)
    draft.replace(model)
    included = {key: len(roster[0]) for key, roster in rosters.items()}
    manifest = dict(cutoff_policy="Largest cutoff maximizing mean flood F1 across the 11 Indian holdouts.",
                    urban_events=included, folds=list(folds), city_groups=CITY_GROUPS,
                    grouped_with_bihar="Patna 2019", model=dict(cutoff=cutoff, columns=BASE, training_rows=N_ROWS,
                    model_path=model.relative_to(WORK).as_posix(), model_sha256=digest(model)),
                    inputs={p.relative_to(WORK).as_posix(): digest(p) for p in
                            [*files, changes, audit_path, point_path, BOUNDARIES, RESULTS / "cohort_audit.csv"]})
    lock_path = RESULTS / "india_lock.json"
    draft = lock_path.with_suffix(".tmp")
    draft.write_text(json.dumps(manifest, indent=2) + "\n")
    draft.replace(lock_path)
    print("India-only cutoff", cutoff, "with", included, flush=True)


def score():
    lock = json.loads((RESULTS / "india_lock.json").read_text())
    assert all(digest(WORK / path) == check for path, check in lock["inputs"].items())
    assert digest(WORK / lock["model"]["model_path"]) == lock["model"]["model_sha256"]
    india = pd.read_csv(RESULTS / "india_holdout_predictions.csv.gz", float_precision="round_trip")
    assert locked_cutoff(india) == lock["model"]["cutoff"]
    old = json.loads((EARLIER / "labels_lock.json").read_text())["models"]
    ref = json.loads((REFERENCE / "india_model_lock.json").read_text())["models"]["E"]
    assert old["E"]["cutoff"] == ref["cutoff"] == .25
    prior = pd.read_csv(PRIOR_SCORES, float_precision="round_trip").query("model in ['E', 'E_urban']")
    assert prior.groupby("model").size().eq(len(SITES)).all()
    configs = {"E": ref, "E_urban": old["E_urban"], KEY: lock["model"]}
    score_variants(configs, (KEY,), 19, prior, EARLIER, RESULTS, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    {"lock": train, "score": score}[parser.parse_args().stage]()
