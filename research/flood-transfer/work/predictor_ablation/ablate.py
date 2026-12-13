"""Leave one new predictor out, select on India, and evaluate three external sets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
LOCKED = HERE.parent / "locked_transfer"
sys.path.insert(0, str(LOCKED))
from benchmark_locked import (
    CUTOFFS, DEFAULT_INDIA, GROUPS, LEAVES, digest, estimator, labels_for,
    load_features, selection, summarize,
)

REGIONS = ("laos", "yangon", "yeoju")
REMOVALS = {
    "aspect": ("aspect_east", "aspect_north"),
    "stream_power_index": ("spi",),
    "relative_elevation": ("relative_elevation_300m",),
    "local_relief": ("relief_300m",),
    "channel_density": ("channel_fraction_1km",),
}


def india_data():
    source = pd.read_csv(DEFAULT_INDIA, usecols=["event", "flooded"])
    y = source.flooded.to_numpy()
    assert np.array_equal(np.bincount(y), [16000, 16000])
    assert source.groupby("event").size().eq(8000).all()
    x = load_features("india", LOCKED / "sampled")
    assert len(x) == len(source)
    return x, y, source.event.to_numpy()


def make_model(features, leaf):
    pipeline = estimator(15, leaf)
    preprocessing = pipeline.steps[0][1]
    allowed = set(features)
    transformations = [
        (name, transformer, [column for column in columns if column in allowed])
        for name, transformer, columns in preprocessing.transformers
    ]
    assert set(column for _, _, columns in transformations for column in columns) == allowed
    preprocessing.set_params(transformers=transformations)
    return pipeline


def source_fingerprints():
    return {
        "labels_and_events": digest(DEFAULT_INDIA),
        "first_eleven": digest(HERE.parent / "laos_shared/sampled/india.csv"),
        "additional_four": digest(LOCKED / "sampled/india.csv"),
        "previous_lock": digest(LOCKED / "results/locked_selection.json"),
    }


def atomic_json(data, path):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(path)


def choose(out):
    x, y, events = india_data()
    fits = {}
    grid_scores = []
    event_scores = []
    holdouts = pd.DataFrame({"rid": x.index, "event": events, "flood": y})
    previous = json.loads((LOCKED / "results/locked_selection.json").read_text())
    for variant, removed in REMOVALS.items():
        features = [f for f in GROUPS[15] if f not in removed]
        assert len(GROUPS[15]) - len(features) == len(removed)
        runs = []
        for leaf in LEAVES:
            holdout_scores = np.full(len(x), np.nan)
            for event in sorted(set(events)):
                test = events == event
                model = make_model(features, leaf)
                model.fit(x.loc[~test, features], y[~test])
                p = model.predict_proba(x.loc[test, features])[:, 1]
                holdout_scores[test] = p
                runs.append((14, leaf, event, y[test], p))
            assert np.isfinite(holdout_scores).all()
            holdouts[f"without_{variant}_leaf_{leaf}"] = holdout_scores
        ranked = selection(runs)
        best = ranked[0]
        fits[variant] = dict(omitted=list(removed), features=features, **best)
        for fit in ranked:
            cutoff = fit["cutoff"]
            leaf = fit["min_samples_leaf"]
            grid_scores.append(dict(removed=variant, leaf=leaf, cutoff=cutoff, **fit["mean"]))
            for event, detail in fit["by_event"].items():
                event_scores.append(dict(removed=variant, leaf=leaf, cutoff=cutoff, event=event, **detail))
        print(variant, f"leaf={best['min_samples_leaf']}", f"cutoff={best['cutoff']:.2f}", best["mean"], flush=True)

    reference = previous["fit"]["selected"]
    assert reference["size"] == 15 and reference["features"] == GROUPS[15]
    manifest = {
        "sklearn_version": sklearn.__version__,
        "source_sha256": source_fingerprints(),
        "selection": "Maximize mean flood F1 across four India event holdouts",
        "leaf_choices": LEAVES,
        "cutoff_choices": CUTOFFS.tolist(),
        "external_ranking": "Equal weight per region. Highest mean accuracy, then mean ROC-AUC and mean F1.",
        "baseline_cutoff_check": reference["cutoff"],
        "ablations": fits,
    }
    atomic_json(manifest, out / "locked_ablation.json")
    pd.DataFrame(grid_scores).to_csv(out / "india_tuning_scores.csv", index=False)
    pd.DataFrame(event_scores).to_csv(out / "india_event_scores.csv", index=False)
    holdouts.to_csv(out / "india_holdout_predictions.csv.gz", index=False)
    print("India-only ablation lock SHA-256", digest(out / "locked_ablation.json"), flush=True)


def compare(out):
    lock_path = out / "locked_ablation.json"
    manifest = json.loads(lock_path.read_text())
    assert manifest["source_sha256"] == source_fingerprints()
    print("Using ablation lock SHA-256", digest(lock_path), flush=True)
    x, y, _ = india_data()
    targets, predictions = {}, {}
    for region in REGIONS:
        features = load_features(region, LOCKED / "sampled")
        labels = labels_for(region)
        assert len(features) == len(labels)
        targets[region] = features, labels
        predictions[region] = pd.DataFrame({"rid": features.index, "flood": labels})
    main_rows, fixed_rows = [], []

    previous = json.loads((LOCKED / "results/locked_selection.json").read_text())
    known = pd.read_csv(LOCKED / "results/external_scores.csv")
    for region, target in predictions.items():
        archived = pd.read_csv(LOCKED / f"results/{region}_predictions.csv.gz")
        assert np.array_equal(archived.rid, target.rid) and np.array_equal(archived.flood, target.flood)
        for key, variant in (("selected", "full_15"), ("comparison", "prior_11")):
            fit = previous["fit"][key]
            prob = archived[key].to_numpy()
            target[variant] = prob
            result = summarize(target.flood.to_numpy(), prob, fit["cutoff"])
            old = known[(known.place == region) & (known.fit == key)].iloc[0]
            assert all(np.isclose(old[k], result[k]) for k in ["accuracy", "roc_auc", "f1"])
            main_rows.append(dict(region=region, variant=variant, features=fit["size"],
                                  leaf=fit["min_samples_leaf"], cutoff=fit["cutoff"], **result))

    for removed, fit in manifest["ablations"].items():
        cols = fit["features"]
        model = make_model(cols, fit["min_samples_leaf"]).fit(x[cols], y)
        for region, (xt, yt) in targets.items():
            prob = model.predict_proba(xt[cols])[:, 1]
            predictions[region][f"without_{removed}"] = prob
            result = summarize(yt, prob, fit["cutoff"])
            main_rows.append(dict(region=region, variant=f"without_{removed}", features=14,
                                  leaf=fit["min_samples_leaf"], cutoff=fit["cutoff"], **result))
            common = manifest["baseline_cutoff_check"]
            fixed_rows.append(dict(region=region, variant=f"without_{removed}", features=14,
                                   leaf=fit["min_samples_leaf"], cutoff=common, **summarize(yt, prob, common)))
        print(f"Completed the {removed} omission on all three regions", flush=True)
        del model

    external = pd.DataFrame(main_rows)
    external["balanced_accuracy"] = (external.recall + external.true_negatives /
                                      (external.true_negatives + external.false_alarms)) / 2
    external.to_csv(out / "external_scores.csv", index=False)
    pd.DataFrame(fixed_rows).to_csv(out / "external_at_full_model_cutoff.csv", index=False)
    baseline = external[external.variant == "full_15"].set_index("region")
    deltas = external[external.variant.str.startswith("without_")].copy()
    for metric in ("accuracy", "roc_auc", "f1"):
        deltas[f"delta_{metric}"] = deltas[metric] - deltas.region.map(baseline[metric])
    deltas.to_csv(out / "change_vs_full_15.csv", index=False)

    averages = external.groupby("variant", sort=False).agg(
        mean_accuracy=("accuracy", "mean"), mean_roc_auc=("roc_auc", "mean"), mean_f1=("f1", "mean"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"), lowest_accuracy=("accuracy", "min"),
    ).sort_values(["mean_accuracy", "mean_roc_auc", "mean_f1"], ascending=False)
    averages.to_csv(out / "equal_region_summary.csv")
    for region, frame in predictions.items():
        frame.to_csv(out / f"{region}_predictions.csv.gz", index=False)
    print(averages.round(5).to_string(), flush=True)


if __name__ == "__main__":
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["choose", "compare"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"choose": choose, "compare": compare}[args.stage](args.out)
