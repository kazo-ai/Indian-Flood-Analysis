"""Nested four-event validation of five model families on the 15 predictors."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "locked_transfer"))
from benchmark_locked import CATEGORIES, CUTOFFS, DEFAULT_INDIA, GROUPS, load_features, summarize

FEATURES = GROUPS[15]
SEED = 42
JOBS = 6
CANDIDATES = {
    "Extra Trees": (1, 10),
    "Random Forest": (2, 10),
    "XGBoost": (3, 6),
    "H2 soft voting": ("1:1:1", "2:2:1"),
    "Logistic regression": (0.1, 1.0),
}
PARAMETERS = {
    "Extra Trees": "minimum leaf size",
    "Random Forest": "minimum leaf size",
    "XGBoost": "maximum tree depth",
    "H2 soft voting": "RF:XGB:MLP weights",
    "Logistic regression": "C",
}


def prepare(x_train, x_test):
    numeric = [c for c in FEATURES if c not in CATEGORIES]
    transform = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categories", make_pipeline(
            SimpleImputer(strategy="constant", fill_value=-1),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), CATEGORIES),
    ])
    tr = transform.fit_transform(x_train)
    te = transform.transform(x_test)
    scale = StandardScaler().fit(tr)
    return tr, te, scale.transform(tr), scale.transform(te)


def estimator(name, value):
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=value, max_features="sqrt",
                                    class_weight="balanced", n_jobs=JOBS, random_state=SEED)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=value, max_features="sqrt",
                                      n_jobs=JOBS, random_state=SEED)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=400, max_depth=value, learning_rate=.05, subsample=.8,
                             colsample_bytree=.8, min_child_weight=1, eval_metric="logloss",
                             tree_method="hist", n_jobs=JOBS, random_state=SEED)
    if name == "Logistic regression":
        return LogisticRegression(C=value, max_iter=2000, random_state=SEED)
    raise KeyError(name)


def predict(model, train, y, test):
    model.fit(train, y)
    assert np.array_equal(model.classes_, [0, 1])
    return np.asarray(model.predict_proba(test)[:, 1], dtype=np.float64)


def predict_candidates(x_train, y_train, x_test, choices):
    tr, te, tr_scaled, te_scaled = prepare(x_train, x_test)
    required = {name: set(values) for name, values in choices.items()}
    vote = required.pop("H2 soft voting")
    # Reuse matching RF and XGBoost scores for H2.
    required["Random Forest"].add(2)
    required["XGBoost"].add(6)
    results = {}
    for name, values in required.items():
        matrices = (tr_scaled, te_scaled) if name == "Logistic regression" else (tr, te)
        results[name] = {
            value: predict(estimator(name, value), matrices[0], y_train, matrices[1])
            for value in sorted(values)
        }
    net = MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=SEED)
    p_net = predict(net, tr_scaled, y_train, te_scaled)
    members = np.stack([results["Random Forest"][2], results["XGBoost"][6], p_net])
    results["H2 soft voting"] = {
        weight: np.average(members, axis=0, weights=[int(n) for n in weight.split(":")])
        for weight in sorted(vote)
    }
    return {name: {v: results[name][v] for v in values} for name, values in choices.items()}


def choose_for_event(name, outer_event, events, y, inner_lookup):
    inner_predictions = []
    means = []
    settings = CANDIDATES[name]
    for value in settings:
        predictions = []
        for validation_event in events:
            if validation_event == outer_event:
                continue
            training = tuple(e for e in events if e not in (outer_event, validation_event))
            ix, candidate_scores = inner_lookup[training]
            mask = ix[1] == validation_event
            labels = y[ix[0][mask]]
            p = candidate_scores[name][value][mask]
            predictions.append((labels, p))
        inner_predictions.append(predictions)
        means.append(float(np.mean([roc_auc_score(labels, p) for labels, p in predictions])))

    winner = int(np.argmax(means))
    fold_scores = inner_predictions[winner]
    ratios = []
    for labels, p in fold_scores:
        called = p[:, None] > CUTOFFS[None, :]
        positives = labels.astype(bool)[:, None]
        matched = (called & positives).sum(axis=0)
        ratios.append(2 * matched / (called.sum(axis=0) + positives.sum()))
    f1 = np.mean(ratios, axis=0)
    # Prefer the larger cutoff if F1 is tied to 12 decimal places.
    tied = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    j = tied[-1]
    return settings[winner], float(CUTOFFS[j]), means, float(f1[j])


def flatten(name, event, mode, cutoff, setting, y, p):
    return dict(model=name, event=event, threshold_policy=mode, cutoff=cutoff,
                tuned_parameter=PARAMETERS[name], chosen_value=str(setting),
                **summarize(y, p, cutoff))


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    data = load_features("india", WORK / "locked_transfer/sampled")
    source = pd.read_csv(DEFAULT_INDIA, usecols=["flooded", "event"])
    assert data.index.equals(source.index)
    x = data[FEATURES]
    labels = source.flooded.to_numpy()
    event_ids = source.event.to_numpy()
    events = sorted(source.event.unique())
    assert len(events) == 4
    assert np.array_equal(source.groupby("event")["flooded"].value_counts().to_numpy(), np.full(8, 4000))
    inner_lookup = {}
    for training in combinations(events, 2):
        fit = np.isin(event_ids, training)
        scores = predict_candidates(x.loc[fit], labels[fit], x.loc[~fit], CANDIDATES)
        inner_lookup[training] = ((np.flatnonzero(~fit), event_ids[~fit]), scores)
        print("Completed inner training on", " + ".join(training), flush=True)

    rows, decisions, selections = [], [], []
    for outer_event in events:
        hold = event_ids == outer_event
        choices, cutoffs = {}, {}
        for name, vals in CANDIDATES.items():
            value, cutoff, aucs, f1 = choose_for_event(name, outer_event, events, labels, inner_lookup)
            choices[name] = (value,)
            cutoffs[name] = cutoff
            selections.append(dict(model=name, event=outer_event, parameter=PARAMETERS[name],
                                   first_value=str(vals[0]), first_inner_auc=aucs[0],
                                   second_value=str(vals[1]), second_inner_auc=aucs[1],
                                   chosen_value=str(value), cutoff=cutoff, chosen_inner_f1=f1))
        outcome = predict_candidates(x.loc[~hold], labels[~hold], x.loc[hold], choices)
        for name, candidate in choices.items():
            value = candidate[0]
            p = outcome[name][value]
            rows.append(flatten(name, outer_event, "inner_tuned", cutoffs[name], value, labels[hold], p))
            rows.append(flatten(name, outer_event, "fixed_0.50", .50, value, labels[hold], p))
            decisions.append(pd.DataFrame({
                "row": np.flatnonzero(hold), "event": outer_event, "model": name, "flood": labels[hold],
                "score": p, "inner_tuned_cutoff": cutoffs[name],
            }))
            print(name, outer_event, f"AUC {rows[-2]['roc_auc']:.4f}", f"cutoff {cutoffs[name]:.2f}", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / "event_scores.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "inner_selection.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_csv(out / "holdout_predictions.csv.gz", index=False)
    summary = (result.groupby(["threshold_policy", "model"], sort=False)
               .agg(mean_accuracy=("accuracy", "mean"), mean_roc_auc=("roc_auc", "mean"),
                    mean_f1=("f1", "mean"), floods_caught=("caught_flood", "sum"),
                    floods_total=("actual_flood", "sum"), false_alarms=("false_alarms", "sum"),
                    non_flood_total=("n", "sum"))
               .reset_index())
    summary["non_flood_total"] -= summary["floods_total"]
    summary = summary.sort_values(["threshold_policy", "mean_roc_auc"], ascending=[True, False])
    summary.to_csv(out / "five_model_summary.csv", index=False)
    print(summary.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
