"""Test whether India-trained dated rainfall and flow improve Yangon transfer."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from prepare_india import DATA, WORK, digest
from sample_dynamic import FEATURE, FLOW

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SAMPLED = HERE / "sampled"
PRIOR = WORK / "river_predictor_trial/results"
sys.path.insert(0, str(PRIOR.parent))
from run_trial import CUTOFFS, FEATURES, all_thresholds, estimator, load_150k, metrics, sample_file
from benchmark_locked import load_features
from sample_rivers import coordinate_digest

NAMES = {"static": "17 static predictors", "rain": "17 plus recent rainfall",
         "rain_flow": "17 plus recent rainfall and modeled flow", "full_static": "Frozen 150k static reference"}
FEATURE_SETS = {"static": FEATURES["add"], "rain": FEATURES["add"] + [FEATURE],
                "rain_flow": FEATURES["add"] + [FEATURE, FLOW]}


def dynamic_table(site):
    path = DATA / f"{site}_dynamic.csv"
    event_path = DATA / f"{site}_events.csv"
    roster_path = DATA / f"{site}_locations.csv"
    receipt_path = DATA / f"{site}_dynamic.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["feature_sha256"] == digest(path) and receipt["sampling_roster_sha256"] == digest(roster_path)
    assert receipt["event_ledger_sha256"] == digest(event_path)
    data = pd.read_csv(path, index_col="rid", float_precision="round_trip")
    roster = pd.read_csv(roster_path, index_col="rid")
    ledger = pd.read_csv(event_path).set_index("event")
    assert data.index.equals(roster.index) and data.event.equals(roster.event)
    assert data.anchor.equals(data.event.map(ledger.anchor))
    assert data[FLOW].notna().all()
    return data[[FEATURE, FLOW]], roster, ledger, [path, receipt_path, event_path, roster_path,
                                                   DATA / f"{site}_river_flow.csv"]


def train():
    x, labels, paths, _, _ = load_150k(write_roster=False)
    river, _, static_paths = sample_file("india")
    dynamic, roster, event_info, dynamic_paths = dynamic_table("india")
    assert len(x) == 150_000 and len(roster) == 68_082 and len(event_info) == 21
    assert labels.loc[roster.index, "event"].equals(roster.event)
    np.testing.assert_array_equal(labels.loc[roster.index, "flooded"], roster.flooded)
    np.testing.assert_allclose(labels.loc[roster.index, ["lon", "lat"]], roster[["lon", "lat"]], rtol=0, atol=1e-12)
    x = x.join(river).loc[roster.index].join(dynamic)
    y = roster.flooded.to_numpy()
    groups = roster.event.map(event_info.region)
    assert groups.notna().all()
    folds = list(GroupKFold(n_splits=4).split(x, y, groups=groups))
    event_rows = {name: roster.event.eq(name).to_numpy() for name in event_info.index}
    fold_id = np.full(len(roster), -1)
    for fold, (fit, test) in enumerate(folds):
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[test])
        fold_id[test] = fold
    assert (fold_id >= 0).all()

    oof, grid, scores, models = [], [], [], {}
    for key, columns in FEATURE_SETS.items():
        probabilities = np.full(len(y), np.nan)
        selected = x[columns]
        for fold, (fit, test) in enumerate(folds):
            fitted = estimator(15, leaf=1, columns=columns).fit(selected.iloc[fit], y[fit])
            probabilities[test] = fitted.predict_proba(selected.iloc[test])[:, 1]
            del fitted
            print(f"{key}: scored India fold {fold + 1} of {len(folds)}", flush=True)
        assert np.isfinite(probabilities).all()
        mean_f1 = np.mean([all_thresholds(y[take], probabilities[take]) for take in event_rows.values()], axis=0)
        best = np.flatnonzero(np.isclose(mean_f1, mean_f1.max(), rtol=0, atol=1e-12))[-1]
        cutoff = float(CUTOFFS[best])
        grid.extend(dict(model_key=key, cutoff=float(t), mean_event_f1=float(s)) for t, s in zip(CUTOFFS, mean_f1))
        oof.append(pd.DataFrame(dict(rid=roster.index, event=roster.event.to_numpy(), fold=fold_id,
                                    model_key=key, flood=y, score=probabilities)))
        event_scores = [dict(model_key=key, event=event, region=event_info.loc[event, "region"], cutoff=cutoff,
                             **metrics(y[take], probabilities[take], cutoff)) for event, take in event_rows.items()]
        scores.extend(event_scores)
        path = RESULTS / f"{key}.joblib"
        temp = path.with_suffix(".tmp")
        full = estimator(15, leaf=1, columns=columns).fit(selected, y)
        joblib.dump(full, temp, compress=3)
        temp.replace(path)
        del full
        models[key] = dict(columns=columns, cutoff=cutoff, model_path=path.relative_to(WORK).as_posix(),
                           model_sha256=digest(path), rows=len(y), mean_india_event_f1=float(mean_f1[best]),
                           mean_india_event_auc=float(np.mean([row["roc_auc"] for row in event_scores])))
        print(key, models[key], flush=True)

    frozen_lock = PRIOR / "india_model_lock.json"
    frozen = json.loads(frozen_lock.read_text())["models"]["add"]
    assert frozen["columns"] == FEATURES["add"] and digest(WORK / frozen["model_path"]) == frozen["model_sha256"]
    chosen = max(models, key=lambda key: (round(models[key]["mean_india_event_auc"], 12),
                                          round(models[key]["mean_india_event_f1"], 12)))
    models["full_static"] = {key: frozen[key] for key in ("columns", "cutoff", "model_path", "model_sha256")}
    models["full_static"]["rows"] = frozen["training_rows"]
    inputs = paths + static_paths + dynamic_paths + [frozen_lock, DATA / "india_inputs.json"]
    lock = dict(models=models, india_selected_model=chosen, selection="Highest mean India event ROC-AUC, then flood F1.",
                cutoff_rule="Maximize mean flood F1 over India events. Largest tied threshold. Flood is score > cutoff.",
                holdout_rule="Four folds hold out whole states, keeping each event within one fold.",
                input_sha256={path.relative_to(WORK).as_posix(): digest(path) for path in inputs})
    pd.DataFrame(scores).to_csv(RESULTS / "india_event_scores.csv", index=False)
    pd.DataFrame(grid).to_csv(RESULTS / "india_cutoff_search.csv", index=False)
    pd.concat(oof, ignore_index=True).to_csv(RESULTS / "india_predictions.csv.gz", index=False)
    temporary = RESULTS / "india_lock.tmp"
    temporary.write_text(json.dumps(lock, indent=2) + "\n")
    temporary.replace(RESULTS / "india_lock.json")
    print(f"India-selected model is {chosen}.", flush=True)


def score():
    lock = json.loads((RESULTS / "india_lock.json").read_text())
    assert all(digest(WORK / path) == checksum for path, checksum in lock["input_sha256"].items())
    dynamic, roster, event_info, sources = dynamic_table("yangon")
    base_path = SAMPLED / "yangon.csv"
    base_receipt = SAMPLED / "yangon_features.json"
    base_labels = SAMPLED / "yangon_labels.csv"
    metadata = json.loads(base_receipt.read_text())
    assert digest(base_path) == metadata["feature_sha256"] and digest(base_labels) == metadata["label_sha256"]
    base = load_features("yangon", SAMPLED)
    rivers_path = SAMPLED / "river_neighborhood/yangon.csv"
    rivers_receipt = rivers_path.with_suffix(".json")
    metadata = json.loads(rivers_receipt.read_text())
    assert digest(rivers_path) == metadata["feature_sha256"]
    original_coordinates = pd.read_csv(DATA / "yangon_locations.csv", index_col="rid", float_precision="round_trip")
    assert coordinate_digest(original_coordinates) == metadata["coordinate_sha256"]
    rivers = pd.read_csv(rivers_path, index_col="rid", float_precision="round_trip")
    assert base.index.equals(roster.index) and rivers.index.equals(roster.index)
    x = base.join(rivers).join(dynamic)
    y = roster.flooded.to_numpy()
    records, aggregate, output = [], [], roster.copy()
    output["anchor"] = output.event.map(event_info.anchor)
    output["label_source"] = output.event.map(event_info.source)
    for key, detail in lock["models"].items():
        path = WORK / detail["model_path"]
        assert digest(path) == detail["model_sha256"]
        model = joblib.load(path)
        probabilities = model.predict_proba(x[detail["columns"]])[:, 1]
        del model
        cutoff = detail["cutoff"]
        output[f"{key}_score"] = probabilities
        output[f"{key}_flood_call"] = (probabilities > cutoff).astype(int)
        aggregate.append(dict(model_key=key, model=NAMES[key], cutoff=cutoff, **metrics(y, probabilities, cutoff)))
        for event in event_info.index:
            take = roster.event.eq(event).to_numpy()
            records.append(dict(event=event, anchor=event_info.loc[event, "anchor"], model_key=key, cutoff=cutoff,
                                label_source=event_info.loc[event, "source"], **metrics(y[take], probabilities[take], cutoff)))
        print(f"{key}: scored {len(y):,} dated Yangon observations.", flush=True)

    sources += [base_path, base_labels, base_receipt, rivers_path, rivers_receipt]
    event_results = pd.DataFrame(records)
    macro = event_results.groupby("model_key")[["accuracy", "balanced_accuracy", "roc_auc", "f1"]].mean().add_prefix("mean_event_")
    pd.DataFrame(aggregate).join(macro, on="model_key").to_csv(RESULTS / "yangon_summary.csv", index=False)
    event_results.to_csv(RESULTS / "yangon_event_scores.csv", index=False)
    output.to_csv(RESULTS / "yangon_predictions.csv.gz")
    (RESULTS / "yangon_input_hashes.json").write_text(json.dumps(
        {path.relative_to(WORK).as_posix(): digest(path) for path in sources}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    RESULTS.mkdir(exist_ok=True)
    {"lock": train, "score": score}[parser.parse_args().stage]()
