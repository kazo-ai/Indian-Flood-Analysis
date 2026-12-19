"""Find the maximum test-sample accuracy on each archived score series."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dashboard.data_sources import EXTENDED_100K_RESULTS, MODEL_MANIFEST, TRANSFER

OUTPUT = TRANSFER / "outputs" / "external_best_accuracy_cutoffs.csv"


def threshold_counts(flood, scores, cutoffs):
    positives = np.sort(scores[flood])
    negatives = np.sort(scores[~flood])
    caught = len(positives) - positives.searchsorted(cutoffs, side="right")
    alarms = len(negatives) - negatives.searchsorted(cutoffs, side="right")
    return caught, alarms


def best_cutoff(flood, scores, locked):
    # Strictly greater scores are flooded, so predictions change only at observed scores.
    cutoffs = np.unique(np.r_[0.0, 1.0, locked, scores])
    caught, alarms = threshold_counts(flood, scores, cutoffs)
    correct = caught + (~flood).sum() - alarms
    locked_correct = correct[np.searchsorted(cutoffs, locked)]
    if locked_correct == correct.max():
        return locked
    return float(cutoffs[correct == correct.max()][-1])


def summarize(flood, scores, cutoff):
    calls = scores > cutoff
    tp = int((calls & flood).sum())
    fp = int((calls & ~flood).sum())
    positives = int(flood.sum())
    return {
        "n": len(flood), "actual_flood": positives, "actual_dry": len(flood) - positives,
        "accuracy": float((calls == flood).mean()),
        "f1": 2 * tp / (positives + tp + fp), "recall": tp / positives,
        "caught_flood": tp, "missed_flood": positives - tp, "false_alarms": fp,
    }


def benchmark_rows():
    released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).query('model in ["A", "E"]')
    for site, records in released.groupby("site", sort=False):
        source = Path("india_def_150k/results") / f"{site}_predictions.csv.gz"
        for record in records.itertuples():
            assert record.cutoff == MODEL_MANIFEST["models"][record.model]["cutoff"]
            yield source, f"{record.model}_score", record

    directory = Path("india_events_100k/results")
    older = pd.read_csv(TRANSFER / "work" / directory / "external_scores.csv")
    older = older.query('model_key == "more" and cutoff_policy == "india_locked"')
    older = older.rename(columns={"region": "site"}).assign(model="100k")
    for record in older.itertuples():
        assert record.cutoff == 0.26
        yield directory / f"{record.site}_predictions.csv.gz", "more_score", record

    additional = pd.read_csv(EXTENDED_100K_RESULTS)
    for record in additional.itertuples():
        assert record.cutoff == 0.26 and record.model == "100k"
        yield Path("extra_trees_100k_additional") / f"{record.site}_predictions.csv.gz", "more_score", record

    bonn = pd.read_csv(TRANSFER / "outputs" / "bonn_2021" / "results.csv")
    bonn = bonn.rename(columns={"flood_f1": "f1"}).assign(site="bonn")
    for record in bonn.itertuples():
        assert record.cutoff == MODEL_MANIFEST["models"][record.model]["cutoff"]
        yield Path("germany_2021/predictions.csv"), f"{record.model}_score", record


def generate(work, output):
    rows = []
    for source, score_column, record in benchmark_rows():
        points = pd.read_csv(work / source, usecols=["rid", "flood", score_column],
                             float_precision="round_trip")
        assert points.rid.is_unique and len(points) == record.n
        assert set(points.flood.unique()) == {0, 1} and points[score_column].between(0, 1).all()
        flood = points.flood.to_numpy(dtype=bool)
        scores = points[score_column].to_numpy()
        auc = roc_auc_score(flood, scores)
        locked = summarize(flood, scores, record.cutoff)
        compare = ("n", "actual_flood", "accuracy", "f1", "caught_flood", "missed_flood", "false_alarms")
        np.testing.assert_allclose([locked[key] for key in compare] + [auc],
                                   [getattr(record, key) for key in compare] + [record.roc_auc],
                                   rtol=0, atol=1e-12, err_msg=f"{record.site} {record.model}")
        cutoff = best_cutoff(flood, scores, record.cutoff)
        best = summarize(flood, scores, cutoff)
        assert best["accuracy"] >= locked["accuracy"]
        rows.append(dict(site=record.site, model=record.model, cutoff=cutoff, **best, roc_auc=auc,
                         locked_cutoff=record.cutoff, locked_accuracy=locked["accuracy"],
                         source=str(source), score_column=score_column))

    table = pd.DataFrame(rows)
    assert not table.duplicated(["site", "model"]).any()
    assert table.groupby("model").size().to_dict() == {"100k": 13, "A": 13, "E": 13}
    table.to_csv(output, index=False)
    print(f"Verified all {len(table)} archived score series and wrote {output.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Workspace work directory containing archived predictions.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    generate(args.work, args.output)
