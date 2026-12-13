"""Verify dated inputs, the India lock, and the Yangon confusion counts."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from run_dated import DATA, FEATURE_SETS, RESULTS, WORK, digest, metrics
from sample_dynamic import FLOWS


def verify_inputs(site):
    events = pd.read_csv(DATA / f"{site}_events.csv").set_index("event")
    manifest = json.loads((DATA / f"{site}_dynamic.json").read_text())
    flow = pd.read_csv(DATA / f"{site}_river_flow.csv")
    assert set(events.anchor) == {entry["anchor"] for entry in manifest["rainfall"]}
    for entry in manifest["rainfall"]:
        expected = pd.date_range(end=pd.Timestamp(entry["anchor"]) - pd.Timedelta(days=1), periods=3)
        assert pd.to_datetime(entry["days"]).equals(expected)
    for row in flow.itertuples():
        days = pd.to_datetime(row.flow_days.split(" / "))
        expected = pd.date_range(end=pd.Timestamp(events.loc[row.event, "anchor"]) - pd.Timedelta(days=1), periods=3)
        assert days.equals(expected)
        path = FLOWS / f"{row.geoglows_river_id}.csv"
        assert digest(path) == row.flow_source_sha256
        raw = pd.read_csv(path)
        daily = raw.set_index(pd.to_datetime(raw.time, utc=True).dt.tz_localize(None))[str(row.geoglows_river_id)]
        np.testing.assert_allclose(daily.reindex(days).max(), row.preceding_daily_max_m3s, atol=1e-12)
        np.testing.assert_allclose(daily.loc["1981":"2010"].quantile(.95), row.historical_q95_m3s, atol=1e-12)


def verify_india(lock):
    oof = pd.read_csv(RESULTS / "india_predictions.csv.gz", float_precision="round_trip")
    sweep = pd.read_csv(RESULTS / "india_cutoff_search.csv", float_precision="round_trip")
    regions = pd.read_csv(DATA / "india_events.csv").set_index("event").region
    ranking = {}
    for key in FEATURE_SETS:
        part = oof.loc[oof.model_key.eq(key)].copy()
        part["state"] = part.event.map(regions)
        assert part.rid.is_unique and part.groupby("state").fold.nunique().eq(1).all()
        by_event = list(part.groupby("event"))
        assert len(by_event) == 21
        rows = sweep[sweep.model_key.eq(key)]
        f1 = np.mean([[f1_score(group.flood, group.score > cutoff) for cutoff in rows.cutoff]
                      for _, group in by_event], axis=0)
        auc = np.mean([roc_auc_score(group.flood, group.score) for _, group in by_event])
        np.testing.assert_allclose(f1, rows.mean_event_f1, atol=1e-12, rtol=0)
        best = rows.cutoff[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)].max()
        assert best == lock["models"][key]["cutoff"]
        np.testing.assert_allclose(auc, lock["models"][key]["mean_india_event_auc"], rtol=0, atol=1e-12)
        ranking[key] = (round(float(auc), 12), round(float(f1.max()), 12))
    assert lock["india_selected_model"] == max(ranking, key=ranking.get)


def verify_row(row, table, lock):
    y = table.flooded.to_numpy()
    p = table[f"{row.model_key}_score"].to_numpy()
    assert row.cutoff == lock["models"][row.model_key]["cutoff"]
    calls = p > row.cutoff
    np.testing.assert_array_equal(calls, table[f"{row.model_key}_flood_call"])
    tn, fp, fn, tp = confusion_matrix(y, calls, labels=[0, 1]).ravel()
    assert (tn, fp, fn, tp) == (row.true_negatives, row.false_alarms, row.missed_flood, row.caught_flood)
    measured = [accuracy_score(y, calls), balanced_accuracy_score(y, calls), roc_auc_score(y, p), f1_score(y, calls)]
    np.testing.assert_allclose(measured, [row.accuracy, row.balanced_accuracy, row.roc_auc, row.f1], rtol=0, atol=1e-12)


def verify_yangon(lock):
    predictions = pd.read_csv(RESULTS / "yangon_predictions.csv.gz", index_col="rid", float_precision="round_trip")
    labels = pd.read_csv(DATA / "yangon_locations.csv", index_col="rid")
    np.testing.assert_array_equal(predictions.event, labels.event)
    np.testing.assert_array_equal(predictions.flooded, labels.flooded)
    assert len(labels) == 6518 and predictions.event.nunique() == 5
    events = pd.read_csv(RESULTS / "yangon_event_scores.csv", float_precision="round_trip")
    summary = pd.read_csv(RESULTS / "yangon_summary.csv", float_precision="round_trip").set_index("model_key", drop=False)
    for row in events.itertuples():
        verify_row(row, predictions.loc[predictions.event.eq(row.event)], lock)
    for row in summary.itertuples():
        verify_row(row, predictions, lock)
    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "f1"]
    means = events.groupby("model_key")[metric_cols].mean().reindex(summary.index)
    np.testing.assert_allclose(means, summary[[f"mean_event_{c}" for c in metric_cols]], rtol=0, atol=1e-12)
    cutoff = lock["models"]["static"]["cutoff"]
    shared = [dict(model_key=key, cutoff=cutoff,
                   **metrics(predictions.flooded.to_numpy(), predictions[f"{key}_score"].to_numpy(), cutoff))
              for key in FEATURE_SETS]
    pd.DataFrame(shared).to_csv(RESULTS / "yangon_common_static_cutoff.csv", index=False)


if __name__ == "__main__":
    lock = json.loads((RESULTS / "india_lock.json").read_text())
    assert all(digest(WORK / p) == h for p, h in lock["input_sha256"].items())
    assert all(digest(WORK / details["model_path"]) == details["model_sha256"] for details in lock["models"].values())
    external_hashes = json.loads((RESULTS / "yangon_input_hashes.json").read_text())
    assert all(digest(WORK / p) == h for p, h in external_hashes.items())
    verify_inputs("india")
    verify_inputs("yangon")
    verify_india(lock)
    verify_yangon(lock)
    print("Verified five dated Yangon cohorts, rain and discharge histories, India-only selection, and all scores.")
