"""Train on five additional Indian drainages and evaluate the frozen model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PREVIOUS = WORK / "india_basin_expansion"
SAMPLES = HERE / "samples"
RESULTS = HERE / "results"
NAMES = {"baseline": "Previous India training", "more": "More India flood events"}
PER_CLASS = 2000

sys.path.insert(0, str(PREVIOUS))
from run import CUTOFFS, GROUPS, ORIGINAL_REGIONS, PLACES, all_thresholds, digest, estimator, india_data, load_features, metrics


def new_data(*, prior_data=None, samples=SAMPLES, results=RESULTS, write_roster=True,
             excluded_events=(), event_caps=None):
    if prior_data is None:
        previous_x, previous_labels, paths, _ = india_data(write_roster=False)
    else:
        previous_x, previous_labels, paths = prior_data
    candidates = samples / "candidate_selection.csv"
    selection = pd.read_csv(candidates)
    selected = selection.loc[selection.selection.eq("selected")]
    tables = [previous_x]
    rosters = [previous_labels]
    retained, sample_counts = [], []
    paths.append(candidates)
    for item in selected.itertuples():
        event = item.event
        label_path = samples / f"{event}_labels.csv"
        sample_path = samples / f"{event}.csv"
        feature_receipt = samples / f"{event}_features.json"
        label_receipt = samples / f"{event}_labels.json"
        receipt = json.loads(feature_receipt.read_text())
        assert digest(label_path) == receipt["label_sha256"] and digest(sample_path) == receipt["feature_sha256"]
        x = load_features(event, samples)[GROUPS[15]]
        labels = pd.read_csv(label_path, index_col="rid")
        assert x.index.equals(labels.index) and len(labels) == receipt["rows"]
        assert labels.event.eq(event).all() and labels.region.eq(item.region).all()
        assert labels.hydrobasins_main_basin.eq(item.hydrobasins_main_basin).all()
        assert labels.flooded.isin([0, 1]).all()
        complete = labels.loc[x.notna().all(axis=1)]
        counts = complete.flooded.value_counts().reindex([0, 1], fill_value=0)
        cap = PER_CLASS if event_caps is None else event_caps.get(event, PER_CLASS)
        count = min(cap, int(counts.min()))
        table = dict(event=event, region=item.region, catalog_dates=item.catalog_dates, dfo_id=item.dfo_id,
                     hydrobasins_main_basin=item.hydrobasins_main_basin, sampled_rows=len(labels),
                     complete_flood=int(counts[1]), complete_dry=int(counts[0]))
        if event in excluded_events:
            sample_counts.append(dict(**table, retained_rows=0, status="excluded by spatial buffer"))
            continue
        if event_caps is not None and event not in event_caps:
            sample_counts.append(dict(**table, retained_rows=0, status="outside fixed training cohort"))
            continue
        if count < 300:
            sample_counts.append(dict(**table, retained_rows=0, status="too few complete rows"))
            continue
        kept = complete.groupby("flooded").sample(n=count, random_state=42).sort_index()
        tables.append(x.loc[kept.index])
        rosters.append(kept[["lon", "lat", "event", "flooded", "region"]].assign(is_original=False))
        retained.append(kept)
        sample_counts.append(dict(**table, retained_rows=len(kept), status="used"))
        paths.extend([label_path, sample_path, feature_receipt, label_receipt])
        print(f"{item.region}: {len(kept):,} added rows ({count:,} in each class).", flush=True)

    final_labels = pd.concat(rosters, ignore_index=True)
    existing_regions = set(previous_labels.region)
    new_regions = set(final_labels.region) - existing_regions
    assert len(new_regions) >= 2 and previous_labels.index.equals(previous_x.index)
    new_labels = pd.concat(retained)
    assert not new_labels.duplicated(["lon", "lat"]).any()
    if write_roster:
        new_labels.to_csv(results / "new_india_training_roster.csv")
        pd.DataFrame(sample_counts).to_csv(results / "new_india_basins.csv", index=False)
    return pd.concat(tables, ignore_index=True), final_labels, paths, len(previous_labels), new_regions


def load_model(path, expected):
    assert digest(path) == expected
    return joblib.load(path)


def train(*, data_loader=new_data, reference=PREVIOUS / "results", reference_key="expanded",
          results=RESULTS, core_and_new_holdouts_only=False, extra_fold_exclusions=None,
          cutoff_holdouts_only=False):
    x, labels, paths, baseline_count, new_regions = data_loader()
    y = labels.flooded.to_numpy()
    baseline_rows = np.arange(len(labels)) < baseline_count
    previous_lock = reference / "india_model_lock.json"
    old_manifest = json.loads(previous_lock.read_text())
    old = old_manifest["models"][reference_key]
    assert old.get("training_rows", old.get("rows")) == baseline_count
    assert old_manifest["features"] == list(x.columns)
    model_path = WORK / old["model_path"] if "model_path" in old else reference / f"{reference_key}.joblib"
    baseline_model = load_model(model_path, old["model_sha256"])
    source_predictions = reference / "india_holdout_predictions.csv.gz"
    previous = pd.read_csv(source_predictions, float_precision="round_trip")
    previous = previous.loc[previous.model_key.eq(reference_key)].sort_values("rid")
    assert previous.rid.is_unique and previous.rid.between(0, baseline_count - 1).all()
    assert np.array_equal(previous.region, labels.loc[previous.rid, "region"])
    if "event" in previous:
        assert np.array_equal(previous.event, labels.loc[previous.rid, "event"])
    target_column = "flooded" if "flooded" in previous else "flood"
    assert np.array_equal(previous[target_column], y[previous.rid.to_numpy()])
    paths.extend([previous_lock, source_predictions])
    selection_regions = sorted(set(ORIGINAL_REGIONS.values()))
    regions = new_regions | set(selection_regions) if core_and_new_holdouts_only else set(labels.region)
    if cutoff_holdouts_only:
        regions = selection_regions
    masks = {region: labels.region.eq(region).to_numpy() for region in sorted(regions)}
    extra_fold_exclusions = extra_fold_exclusions or {}
    fold_scores = {"baseline": {}, "more": {}}
    for region, hold in masks.items():
        if region in new_regions:
            p = baseline_model.predict_proba(x.loc[hold])[:, 1]
        else:
            recorded = previous.loc[previous.region.eq(region)]
            assert np.array_equal(recorded.rid, np.flatnonzero(hold))
            p = recorded.score.to_numpy()
        fold_scores["baseline"][region] = (p, int((baseline_rows & ~hold).sum()))
        fit_rows = ~hold & ~labels.region.isin(extra_fold_exclusions.get(region, ())).to_numpy()
        fitted = estimator(15, leaf=1).fit(x.loc[fit_rows], y[fit_rows])
        fold_scores["more"][region] = (fitted.predict_proba(x.loc[hold])[:, 1], int(fit_rows.sum()))
        del fitted
        print(f"Scored the full Indian holdout for {region}.", flush=True)
    del baseline_model

    sweep, scored, predictions, summaries = [], [], [], {}
    for key, name in NAMES.items():
        selected_f1 = np.mean([all_thresholds(y[masks[r]], fold_scores[key][r][0]) for r in selection_regions],
                              axis=0)
        tied = np.flatnonzero(np.isclose(selected_f1, selected_f1.max(), rtol=0, atol=1e-12))
        cutoff = float(CUTOFFS[tied[-1]])
        summaries[key] = dict(name=name, cutoff=cutoff, rows=baseline_count if key == "baseline" else len(x),
                              india_cutoff_selection_mean_f1=float(selected_f1[tied[-1]]))
        sweep.extend(dict(model_key=key, cutoff=float(c), mean_region_f1=float(s))
                     for c, s in zip(CUTOFFS, selected_f1))
        for region, mask in masks.items():
            p, fit_rows = fold_scores[key][region]
            scored.append(dict(model_key=key, region=region, cutoff=cutoff, training_rows=fit_rows,
                               cutoff_selection=region in selection_regions, **metrics(y[mask], p, cutoff)))
            predictions.append(pd.DataFrame(dict(rid=np.flatnonzero(mask), region=region,
                                                 model_key=key, flood=y[mask], score=p)))

    assert summaries["baseline"]["cutoff"] == old["cutoff"]
    final = estimator(15, leaf=1).fit(x, y)
    new_path = results / "more_india.joblib"
    temp = new_path.with_suffix(".tmp")
    joblib.dump(final, temp, compress=3)
    temp.replace(new_path)
    for key, path in (("baseline", model_path), ("more", new_path)):
        summaries[key].update(model_path=path.relative_to(WORK).as_posix(), model_sha256=digest(path))

    pd.DataFrame(sweep).to_csv(results / "india_cutoff_search.csv", index=False)
    pd.DataFrame(scored).to_csv(results / "india_holdout_scores.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(results / "india_holdout_predictions.csv.gz", index=False)
    manifest = dict(
        features=GROUPS[15], models=summaries, selection_regions=selection_regions,
        cutoff_rule="Maximum mean flood F1 on the same original Assam, Bihar and Kerala holdouts. "
                    "Larger cutoff breaks ties. Flood means strictly above cutoff.",
        input_sha256={p.relative_to(WORK).as_posix(): digest(p) for p in paths},
    )
    if extra_fold_exclusions:
        manifest["additional_regions_excluded_from_fitting_each_holdout"] = extra_fold_exclusions
    lock = results / "india_model_lock.json"
    temp = lock.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(lock)
    print(summaries, flush=True)


def external(*, reference=PREVIOUS / "results", reference_key="expanded", results=RESULTS):
    lock = json.loads((results / "india_model_lock.json").read_text())
    assert all(digest(WORK / source) == value for source, value in lock["input_sha256"].items())
    assert lock["features"] == GROUPS[15]
    models = {key: load_model(WORK / spec["model_path"], spec["model_sha256"])
              for key, spec in lock["models"].items()}
    sys.path.insert(0, str(WORK))
    from h2_external.run import external_data

    rows = []
    for region in PLACES:
        x, y = external_data(region)
        table = pd.DataFrame(dict(rid=x.index, flood=y))
        common = lock["models"]["baseline"]["cutoff"]
        for key, model in models.items():
            p = model.predict_proba(x[GROUPS[15]])[:, 1]
            cutoff = lock["models"][key]["cutoff"]
            table[f"{key}_score"] = p
            table[f"{key}_flood_call"] = (p > cutoff).astype(int)
            for policy, threshold in (("india_locked", cutoff), ("common_baseline", common)):
                rows.append(dict(region=region, model_key=key, model=NAMES[key], cutoff_policy=policy,
                                 cutoff=threshold, **metrics(y, p, threshold)))
            print(rows[-2], flush=True)
        baseline = pd.read_csv(reference / f"{region}_predictions.csv.gz", float_precision="round_trip")
        assert np.array_equal(baseline.rid, table.rid) and np.array_equal(baseline.flood, y)
        np.testing.assert_allclose(baseline[f"{reference_key}_score"], table.baseline_score, rtol=0, atol=1e-12)
        table.to_csv(results / f"{region}_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(results / "external_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    RESULTS.mkdir(exist_ok=True)
    {"lock": train, "score": external}[parser.parse_args().stage]()
