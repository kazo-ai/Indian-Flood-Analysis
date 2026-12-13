"""Refit Model A with independently checked urban points far from mapped rivers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PREVIOUS = WORK / "india_e_verified_urban"
SAMPLES = PREVIOUS / "samples"
RESULTS = HERE / "results"
LOCK = RESULTS / "india_model_lock.json"
KEY = "A_far_urban"
FAR_M = 1000
SITES = ("laos", "yeoju", "england", "sao_paulo")
EVENTS = ("chennai_2023_checked", "delhi_2023_checked", "patna_2019_checked", "ahmedabad_2024_checked")
OUT = WORK.parent / "outputs/india_150k_A_far_urban_4_sites.csv"
SUBGROUP = OUT.with_name("india_150k_A_far_urban_sao_paulo_by_river_distance.csv")

sys.path.insert(0, str(WORK / "india_e_urban_hydrology"))
from experiment import N_ROWS, BOUNDARIES, REFERENCE, fold_plan, read_layer, revised_training, locked_cutoff
from run_def import BASE, OUT as REFERENCE_SCORES, digest, load_test, locations, metrics, sample_file
from run_trial import estimator, load_150k
from no_annual_rain import verify_metrics
from benchmark_locked import load_features
from sample_rivers import ROSTERS
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import joblib
import numpy as np
import pandas as pd
import sklearn


def write_csv(frame, path, *, index=False):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=index, compression="gzip" if path.suffix == ".gz" else None)
    temporary.replace(path)


def match_far_points(roster, features):
    far = roster[["lon", "lat", "urban_fraction", "flooded"]].join(features[["distance_to_river"]])
    far = far.loc[far.distance_to_river.gt(FAR_M)]
    coordinates = np.column_stack([
        far.lon * np.cos(np.deg2rad(far.lat.mean())) * 111.2 / 2,
        far.lat * 111.2 / 2,
        far.distance_to_river / 1000,
        far.urban_fraction / .20,
    ])
    wet = far.flooded.eq(1).to_numpy()
    wet_row, dry_row = linear_sum_assignment(cdist(coordinates[wet], coordinates[~wet], metric="cityblock"))
    pairs = pd.DataFrame({"flood_rid": far.index[wet][wet_row], "dry_rid": far.index[~wet][dry_row]})
    for column in ("distance_to_river", "urban_fraction"):
        pairs[f"flood_{column}"] = far.loc[pairs.flood_rid, column].to_numpy()
        pairs[f"dry_{column}"] = far.loc[pairs.dry_rid, column].to_numpy()
    keep = roster.index.isin(pairs.flood_rid) | roster.index.isin(pairs.dry_rid)
    assert keep.sum() == 2 * len(pairs) and len(pairs) > 0
    assert roster.loc[keep, "flooded"].sum() == len(pairs) == min(int(wet.sum()), int((~wet).sum()))
    return keep, pairs, int(wet.sum()), int((~wet).sum())


def load_city(event):
    label_path = SAMPLES / f"{event}_labels.csv"
    raster_path = SAMPLES / f"{event}.csv"
    feature_path = SAMPLES / f"{event}_features.json"
    evidence = json.loads(label_path.with_suffix(".json").read_text())
    feature_receipt = json.loads(feature_path.read_text())
    assert evidence["selected"] and evidence["label_sha256"] == feature_receipt["label_sha256"] == digest(label_path)
    assert feature_receipt["feature_sha256"] == digest(raster_path)
    assert all(digest(WORK / file) == sha for file, sha in evidence["evidence"].items())
    roster = pd.read_csv(label_path, index_col="rid")
    assert roster.region.eq(evidence["city"]).all() and roster.event.eq(event).all()
    x = load_features(event, SAMPLES)
    river, river_sources = read_layer(PREVIOUS / "existing/river", event, roster[["lon", "lat"]])
    assert roster.index.equals(x.index) and roster.index.equals(river.index) and len(roster) == feature_receipt["rows"]
    features = x.join(river)[BASE].astype(float)
    sources = [label_path, label_path.with_suffix(".json"), raster_path, feature_path, *river_sources,
               *[WORK / name for name in evidence["evidence"]]]
    return roster, features, evidence, sources


def prepare():
    reference_path = REFERENCE / "india_model_lock.json"
    reference = json.loads(reference_path.read_text())
    a = reference["models"]["baseline"]
    assert a["columns"] == BASE and a["training_rows"] == N_ROWS == 150_000 and a["cutoff"] == .24
    assert digest(WORK / a["model_path"]) == a["model_sha256"]
    base, labels, sources, _, _ = load_150k(write_roster=False)
    extra, coordinates, files = sample_file("india")
    assert len(base) == N_ROWS and base.index.equals(extra.index) and base.index.equals(labels.index)
    np.testing.assert_allclose(labels[["lon", "lat"]], coordinates, rtol=0, atol=1e-12)
    sources.extend(files)
    assert all(digest(path) == reference["inputs"][path.relative_to(WORK).as_posix()] for path in sources)
    sources.extend([reference_path, BOUNDARIES, *[WORK / path for path in ROSTERS]])
    xs, ls, chosen = [base.join(extra)[BASE]], [labels], [np.zeros(N_ROWS, dtype=bool)]
    counts, pair_records = [], []
    for event in EVENTS:
        roster, x, evidence, city_sources = load_city(event)
        keep, pairs, wet, dry = match_far_points(roster, x)
        xs.append(x)
        ls.append(roster[labels.columns.drop("is_original")].assign(is_original=False))
        chosen.append(keep)
        sources.extend(city_sources)
        pair_records.append(pairs.assign(event=event))
        counts.append(dict(event=event, city=evidence["city"], verified_rows=len(roster),
                           far_flood_candidates=wet, far_dry_candidates=dry,
                           added_flood=len(pairs), added_dry=len(pairs), label_evidence=evidence["verification"],
                           source=evidence["report_url"]))
    x, labels = pd.concat(xs, ignore_index=True), pd.concat(ls, ignore_index=True)
    chosen = np.concatenate(chosen)
    assert len(labels) == len(x) == len(chosen)
    assert not labels.iloc[N_ROWS:][["lon", "lat"]].duplicated().any()
    for name in EVENTS:
        assert (labels.event.eq(name) & chosen).any()
    assert x.loc[chosen, "distance_to_river"].gt(FAR_M).all()
    audit, pairs = RESULTS / "urban_source_audit.csv", RESULTS / "matched_far_pairs.csv"
    write_csv(pd.DataFrame(counts), audit)
    write_csv(pd.concat(pair_records, ignore_index=True), pairs)
    print(pd.DataFrame(counts).drop(columns=["label_evidence", "source"]).to_string(index=False), flush=True)
    return x, labels, chosen, [*sources, audit, pairs], reference


def fitted_a(x, y):
    model = estimator(15, leaf=1, columns=BASE)
    model.set_params(extratreesclassifier__n_jobs=4)
    return model.fit(x, y)


def holdout(name, masks, x, y, roster, training):
    test, allowed = masks
    train = allowed & training
    assert not (test & train).any()
    model = fitted_a(x.loc[train], y[train])
    p = model.predict_proba(x.loc[test])[:, 1]
    ids = np.flatnonzero(test)
    scored = pd.DataFrame(dict(rid=ids, region=name, flood=y[test], score=p,
                               distance_to_river=x.loc[test, "distance_to_river"].to_numpy()))
    detail = dict(region=name, training_rows=int(train.sum()), test_events=", ".join(sorted(roster.loc[test, "event"].unique())))
    print(name, detail["training_rows"], "training and", len(scored), "holdout rows.", flush=True)
    return scored, detail


def train():
    assert sklearn.__version__ == "1.8.0"
    RESULTS.mkdir(exist_ok=True)
    x, roster, chosen, sources, reference = prepare()
    y = roster.flooded.to_numpy()
    folds = fold_plan(roster, y, reference, city_groups={"Delhi": ("Delhi",), "Ahmedabad": ("Ahmedabad",)},
                      original_urban_groups={"Bihar": ("Patna",)})
    for event, fold in zip(EVENTS, ("Chennai", "Delhi", "Bihar", "Ahmedabad")):
        test, train = folds[fold]
        membership = roster.event.eq(event).to_numpy()
        assert test[membership].all() and not train[membership].any()
    changes = RESULTS / "training_changes.csv"
    old, training = revised_training(roster, folds, output=changes, new_selection=chosen,
                                    replacement_eligible=x.distance_to_river.le(FAR_M))
    assert training.sum() == N_ROWS and y[training].sum() == 75_000
    assert np.array_equal(training & ~old, chosen)
    assert x.loc[old & ~training, "distance_to_river"].le(FAR_M).all()
    assert (old & ~training).sum() == chosen.sum()
    print("Training cohort replaces", int(chosen.sum()), "rows.", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(holdout, name, masks, x, y, roster, training) for name, masks in folds.items()]
        done = [job.result() for job in jobs]
    points = pd.concat([item[0] for item in done], ignore_index=True)
    assert points.rid.is_unique and points.region.nunique() == len(folds)
    cutoff = locked_cutoff(points)
    print(f"Indian holdouts selected {cutoff:.2f}. Fitting the full 150,000-row model.", flush=True)
    table_path = RESULTS / "india_holdout_metrics.csv"
    data_path = RESULTS / "india_holdout_predictions.csv.gz"
    write_csv(pd.DataFrame([dict(**detail, cutoff=cutoff, **metrics(frame.flood.to_numpy(), frame.score.to_numpy(), cutoff))
                            for frame, detail in done]), table_path)
    write_csv(points, data_path)
    fitted = fitted_a(x.loc[training], y[training])
    checkpoint = RESULTS / f"{KEY}.joblib"
    draft = checkpoint.with_suffix(".tmp")
    joblib.dump(fitted, draft, compress=3)
    draft.replace(checkpoint)
    manifest = dict(
        cutoff_policy="Highest mean flood F1 across the ten geographically grouped Indian holdouts. Larger cutoff breaks ties.",
        model=dict(columns=BASE, cutoff=cutoff, model_path=checkpoint.relative_to(WORK).as_posix(),
                   model_sha256=digest(checkpoint), training_rows=int(training.sum())),
        base_model=reference["models"]["baseline"], training_floods=int(y[training].sum()),
        new_rows=int(chosen.sum()), far_m=FAR_M, holdouts=list(folds),
        matching="Same-event one-to-one nearest assignment on location, distance to mapped river and built-up cover.",
        inputs={p.relative_to(WORK).as_posix(): digest(p) for p in [*sources, changes, table_path, data_path]},
    )
    temporary = LOCK.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(LOCK)


def sao_paulo(points, configs):
    reference_path = WORK / "india_a_urban_predictors/sao_paulo_point_comparison.csv"
    original = pd.read_csv(reference_path, index_col="rid", float_precision="round_trip")
    assert points.index.equals(original.index)
    np.testing.assert_array_equal(points[["flood", "A_call"]], original[["flood", "A_call"]])
    np.testing.assert_allclose(points.distance_to_river, original.distance_to_mapped_river_m, atol=1e-10, rtol=0)
    far = points.distance_to_river.gt(FAR_M)
    assert points.loc[far, "flood"].value_counts().to_dict() == {0: 94, 1: 38}
    rows = []
    for is_far, subset in points.groupby(far):
        y = subset.flood.to_numpy()
        for key, config in configs.items():
            p = subset[key + "_score"].to_numpy()
            cutoff = config["cutoff"]
            old_flood = subset.A_call.eq(1)
            new_flood = subset[key + "_call"].eq(1)
            rows.append(dict(group=">1 km" if is_far else "≤1 km", model=key, cutoff=cutoff,
                             newly_caught=int((subset.flood.eq(1) & new_flood & ~old_flood).sum()),
                             newly_missed=int((subset.flood.eq(1) & ~new_flood & old_flood).sum()),
                             actual_dry=int((y == 0).sum()), **metrics(y, p, cutoff)))
    write_csv(pd.DataFrame(rows), SUBGROUP)


def score():
    lock = json.loads(LOCK.read_text())
    assert all(digest(WORK / path) == sha for path, sha in lock["inputs"].items())
    config = lock["model"]
    assert locked_cutoff(pd.read_csv(RESULTS / "india_holdout_predictions.csv.gz",
                                     float_precision="round_trip")) == config["cutoff"]
    path = WORK / config["model_path"]
    assert digest(path) == config["model_sha256"]
    model = joblib.load(path)
    assert list(model.feature_names_in_) == config["columns"] == BASE
    configs = {"A": lock["base_model"], KEY: config}
    baseline = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'A'").set_index("site")
    results = []
    for site in SITES:
        x, labels = load_test(site)
        archive = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", index_col="rid", float_precision="round_trip",
                              usecols=["rid", "flood", "A_score", "A_call"])
        assert archive.index.equals(x.index) and x.index.equals(locations(site).index)
        np.testing.assert_array_equal(archive.flood, labels.flood)
        np.testing.assert_allclose(archive.A_score, labels.prior_score, rtol=0, atol=1e-12)
        p = model.predict_proba(x[BASE].astype(float))[:, 1]
        archive[KEY + "_score"] = p
        archive[KEY + "_call"] = (p > config["cutoff"]).astype(int)
        archive["distance_to_river"] = x.distance_to_river
        per_site = []
        for key, setting in configs.items():
            y = archive.flood.to_numpy()
            values = metrics(y, archive[key + "_score"].to_numpy(), setting["cutoff"])
            if key == "A":
                np.testing.assert_allclose(list(values.values()), baseline.loc[site, list(values)].to_numpy(float),
                                           rtol=0, atol=1e-12)
            per_site.append(dict(site=site, model=key, cutoff=setting["cutoff"], actual_dry=int((y == 0).sum()),
                                 **values))
        table = pd.DataFrame(per_site)
        verify_metrics(table, archive, configs)
        write_csv(archive, RESULTS / f"{site}_predictions.csv.gz", index=True)
        if site == "sao_paulo":
            sao_paulo(archive, configs)
        results.append(table)
    result = pd.concat(results, ignore_index=True)
    assert len(result) == 8 and not result.duplicated(["site", "model"]).any()
    write_csv(result, OUT)
    print(result.groupby("model")[["accuracy", "roc_auc", "f1", "balanced_accuracy", "recall"]].mean())
    print(pd.read_csv(SUBGROUP).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    {"lock": train, "score": score}[parser.parse_args().stage]()
