"""Choose a false-alarm cutoff on India only, and verify on four external sites."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
LOCKED = WORK / "locked_transfer/results"
ABLATION = WORK / "predictor_ablation/results"
SYLHET = WORK / "new_country/results"
sys.path.insert(0, str(WORK / "locked_transfer"))
from benchmark_locked import DEFAULT_INDIA, digest, summarize

MODELS = ("full_15", "without_local_relief_14")
REGIONS = ("laos", "yangon", "yeoju", "sylhet")
FLOOR_NUMERATOR = 9
FLOOR_DENOMINATOR = 10


def out_the_door_scores():
    source = pd.read_csv(DEFAULT_INDIA, usecols=["event", "flooded"])
    assert source.groupby("event").size().eq(8000).all()
    ablation_path = ABLATION / "india_holdout_predictions.csv.gz"
    ablation = pd.read_csv(ablation_path, float_precision="round_trip")
    assert np.array_equal(ablation.rid, source.index)
    assert np.array_equal(ablation.event, source.event)
    assert np.array_equal(ablation.flood, source.flooded)

    full = json.loads((LOCKED / "locked_selection.json").read_text())["fit"]["selected"]
    slim = json.loads((ABLATION / "locked_ablation.json").read_text())["ablations"]["local_relief"]
    frozen = json.loads((SYLHET / "frozen_models.json").read_text())["models"]
    assert full["size"] == 15 and slim["size"] == 14
    assert set(full["features"]) - set(slim["features"]) == {"relief_300m"}
    assert full["cutoff"] == frozen[MODELS[0]]["cutoff"]
    assert slim["cutoff"] == frozen[MODELS[1]]["cutoff"]

    model_scores = {}
    paths = [DEFAULT_INDIA, ablation_path, LOCKED / "locked_selection.json",
             ABLATION / "locked_ablation.json", SYLHET / "frozen_models.json"]
    for event, frame in source.groupby("event"):
        arrays_file = LOCKED / f"india_predictions/15_{full['min_samples_leaf']}_{event}.npy"
        full_scores = np.load(arrays_file)
        paths.append(arrays_file)
        slim_scores = ablation.loc[frame.index, f"without_local_relief_leaf_{slim['min_samples_leaf']}"].to_numpy()
        y = frame.flooded.to_numpy()
        assert list(np.bincount(y)) == [4_000, 4_000]
        for model, scores, prior in zip(MODELS, [full_scores, slim_scores], [full, slim]):
            assert len(y) == len(scores) and np.isfinite(scores).all()
            metrics = summarize(y, scores, prior["cutoff"])
            previous = prior["by_event"][event]
            assert all(np.isclose(metrics[k], previous[k])
                       for k in ["caught_flood", "false_alarms", "accuracy", "roc_auc", "f1"])
            model_scores.setdefault(model, {})[event] = (y, scores, prior["cutoff"], metrics)
    return model_scores, {str(p.relative_to(WORK)): digest(p) for p in paths}


def candidate_counts(y, p, cutoff):
    predicted = p > cutoff
    return int((predicted & (y == 1)).sum()), int((predicted & (y == 0)).sum())


def choose(out):
    # Select cutoffs from India holdouts.
    models, hashes = out_the_door_scores()
    choices = {}
    all_candidates, per_event = [], []
    for model, holds in models.items():
        old_cutoff = next(iter(holds.values()))[2]
        floors = {
            event: (FLOOR_NUMERATOR * stats["caught_flood"] + FLOOR_DENOMINATOR - 1) // FLOOR_DENOMINATOR
            for event, (_, _, _, stats) in holds.items()
        }
        evaluated = []
        for t in range(round(old_cutoff * 100), 96):
            cutoff = t / 100
            counts = {event: candidate_counts(y, p, cutoff) for event, (y, p, _, _) in holds.items()}
            qualifies = all(counts[event][0] >= floors[event] for event in floors)
            row = dict(model=model, cutoff=cutoff, accepted=qualifies,
                       caught_flood=sum(tp for tp, _ in counts.values()),
                       false_alarms=sum(fp for _, fp in counts.values()))
            evaluated.append(row)
        best = min((r for r in evaluated if r["accepted"]),
                   key=lambda r: (r["false_alarms"], -r["caught_flood"], r["cutoff"]))
        cutoff = best["cutoff"]
        for event, (y, p, old, base) in holds.items():
            new = summarize(y, p, cutoff)
            per_event.append(dict(model=model, event=event, old_cutoff=old, new_cutoff=cutoff,
                                  minimum_floods_to_keep=floors[event],
                                  **{f"old_{k}": v for k, v in base.items()},
                                  **{f"new_{k}": v for k, v in new.items()}))
        choices[model] = {
            "old_cutoff": old_cutoff, "new_cutoff": cutoff, "event_minima": floors,
            "retained_india_floods": best["caught_flood"],
            "india_false_alarms": best["false_alarms"],
        }
        all_candidates.extend(evaluated)
        print(model, choices[model], flush=True)

    lock = {
        "rule": (
            "Minimize false alarms across India event holdouts subject to retaining at least 90% "
            "of the previous true positives on each event, with more true positives and then "
            "lower cutoff as tie breaks."
        ),
        "step": .01,
        "source_hashes": hashes,
        "models": choices,
    }
    temp = out / "thresholds.part"
    temp.write_text(json.dumps(lock, indent=2) + "\n")
    temp.replace(out / "locked_thresholds.json")
    pd.DataFrame(all_candidates).to_csv(out / "india_cutoff_search.csv", index=False)
    pd.DataFrame(per_event).to_csv(out / "india_holdout_comparison.csv", index=False)
    print("Cutoff lock SHA-256", digest(out / "locked_thresholds.json"), flush=True)


def inputs_for_region(region):
    if region == "sylhet":
        data = pd.read_csv(SYLHET / "predictions.csv", float_precision="round_trip")
        previous = pd.read_csv(SYLHET / "scores.csv").set_index("model")
    else:
        data = pd.read_csv(ABLATION / f"{region}_predictions.csv.gz", float_precision="round_trip")
        data = data.rename(columns={"without_local_relief": "without_local_relief_14"})
        old_scores = pd.read_csv(ABLATION / "external_scores.csv")
        previous = old_scores.loc[old_scores.region.eq(region)].set_index("variant")
        previous = previous.rename(index={"without_local_relief": "without_local_relief_14"})
    assert data["flood"].isin([0, 1]).all()
    return data, previous


def evaluate(out):
    lock_path = out / "locked_thresholds.json"
    settings = json.loads(lock_path.read_text())
    assert all(digest(WORK / p) == h for p, h in settings["source_hashes"].items())
    print("Scoring with locked cutoffs", digest(lock_path), flush=True)

    rows = []
    for region in REGIONS:
        data, previous = inputs_for_region(region)
        y = data.flood.to_numpy()
        for model, choice in settings["models"].items():
            p = data[model].to_numpy()
            old = summarize(y, p, choice["old_cutoff"])
            new = summarize(y, p, choice["new_cutoff"])
            known = previous.loc[model]
            assert all(np.isclose(old[key], known[key]) for key in old)
            assert old["roc_auc"] == new["roc_auc"]
            assert new["false_alarms"] <= old["false_alarms"]
            rows.append(dict(region=region, model=model,
                             old_cutoff=choice["old_cutoff"], new_cutoff=choice["new_cutoff"],
                             **{f"old_{k}": v for k, v in old.items()},
                             **{f"new_{k}": v for k, v in new.items()}))
    comparison = pd.DataFrame(rows)
    comparison["false_alarms_avoided"] = comparison.old_false_alarms - comparison.new_false_alarms
    comparison["additional_floods_missed"] = comparison.old_caught_flood - comparison.new_caught_flood
    comparison.to_csv(out / "external_cutoff_comparison.csv", index=False)
    print(comparison[["region", "model", "old_cutoff", "new_cutoff", "new_accuracy", "new_roc_auc",
                      "new_f1", "old_caught_flood", "new_caught_flood",
                      "old_false_alarms", "new_false_alarms"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["choose", "evaluate"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"choose": choose, "evaluate": evaluate}[args.stage](args.out)
