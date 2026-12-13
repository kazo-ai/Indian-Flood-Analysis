"""Verify all 26 holdout runs and rank their mean four-event ROC-AUC."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIVE = HERE.parent / "five_model_india/results"
from run import ARCHIVED, DEFAULT_INDIA, MODEL_KEY

new_results, new_predictions = [], []
for model in ARCHIVED:
    key = MODEL_KEY[model]
    records = pd.read_csv(RESULTS / f"{key}_scores.csv")
    scores = pd.read_csv(RESULTS / f"{key}_predictions.csv.gz", float_precision="round_trip")
    assert len(records) == 8 and set(records.model) == {model}
    assert len(scores) == 32_000 and set(scores.model) == {model}
    new_results.append(records)
    new_predictions.append(scores)

old_events = pd.read_csv(FIVE / "event_scores.csv")
old_predictions = pd.read_csv(FIVE / "holdout_predictions.csv.gz", float_precision="round_trip")
events = pd.concat([old_events, *new_results], ignore_index=True)
predictions = pd.concat([old_predictions, *new_predictions], ignore_index=True)
methods = [*old_events.model.unique(), *ARCHIVED]
assert len(set(methods)) == 26 and set(events.model) == set(methods)
assert len(events) == 208 and len(predictions) == 26 * 32000

source = pd.read_csv(DEFAULT_INDIA, usecols=["event", "flooded"])
assert len(source) == 32_000
for _, group in predictions.groupby("model"):
    ordered = group.sort_values("row")
    assert np.array_equal(ordered.row.to_numpy(), source.index.to_numpy())
    assert np.array_equal(ordered.event.to_numpy(), source.event.to_numpy())
    assert np.array_equal(ordered.flood.to_numpy(), source.flooded.to_numpy())

for (name, event), pred in predictions.groupby(["model", "event"]):
    assert len(pred) == 8000 and pred.row.is_unique and pred.flood.sum() == 4000
    y, p = pred.flood.to_numpy(), pred.score.to_numpy()
    auc = roc_auc_score(y, p)
    for observed in events[(events.model == name) & (events.event == event)].itertuples():
        hit = p > observed.cutoff
        assert np.isclose(auc, observed.roc_auc)
        assert np.isclose(accuracy_score(y, hit), observed.accuracy)
        assert np.isclose(f1_score(y, hit), observed.f1)
        assert int(((y == 1) & hit).sum()) == observed.caught_flood
        assert int(((y == 0) & hit).sum()) == observed.false_alarms

summary = (events.groupby(["threshold_policy", "model"])
           .agg(accuracy=("accuracy", "mean"), roc_auc=("roc_auc", "mean"),
                f1=("f1", "mean"), floods_caught=("caught_flood", "sum"),
                false_alarms=("false_alarms", "sum"), floods_total=("actual_flood", "sum"))
           .reset_index())
summary = summary.sort_values(["threshold_policy", "roc_auc", "model"], ascending=[True, False, True])
summary["auc_rank"] = summary.groupby("threshold_policy", sort=False).cumcount() + 1
summary["config_selection"] = np.where(summary.model.isin(old_events.model.unique()),
                                       "two candidates, inner AUC", "fixed repository configuration")
assert len(summary) == 52 and summary.floods_total.eq(16000).all()
summary.to_csv(RESULTS / "all_26_ranked.csv", index=False)
events.to_csv(RESULTS / "all_26_fold_scores.csv", index=False)
predictions.to_csv(RESULTS / "all_26_holdout_predictions.csv.gz", index=False)
region = events.loc[events.event.isin(["kerala_2018", "bihar_2020"]) & events.threshold_policy.eq("inner_tuned")]
region.groupby("model").roc_auc.mean().sort_values(ascending=False).rename("mean_auc_bihar_kerala").to_csv(
    RESULTS / "bihar_kerala_auc.csv")
print(summary[summary.threshold_policy.eq("inner_tuned")].round(5).to_string(index=False))
print("Verified", len(predictions), "held-out predictions and", len(events), "fold summaries.")
