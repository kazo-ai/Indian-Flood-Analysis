"""Four controlled variants of E on India-only train and cutoff-selection folds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import joblib
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

from urban_sources import EVENTS, HERE
from urban_existing import CACHED, urban_points
from sample_hydrology import DEPRESSION, OUT as HYDRO, UPSTREAM

WORK = HERE.parent
sys.path.insert(0, str(WORK / "india_def_150k"))
from aspect_curvature import external_tables
from event_balanced_e import RESULTS as PRIOR_HOLDOUTS, locked_cutoff
from india_cutoffs import ASSET as BASIN_ASSET, BOUNDARIES, BUFFER_KM, EARTH_RADIUS_KM, added_splits
from features import locations
from no_annual_rain import EXTRA_FEATURES, SITES, verify_metrics
from run_def import FEATURES, OUT as REFERENCE_SCORES, RESULTS as REFERENCE, digest, metrics, sample_file
from run_trial import estimator, load_150k
from sample_rivers import coordinate_digest
from sklearn.neighbors import BallTree

RESULTS = HERE / "results"
OUT = WORK.parent / "outputs/india_150k_E_urban_hydrology_10_sites.csv"
N_ROWS = 150_000
BASE = FEATURES["E"]
NEW = [DEPRESSION, UPSTREAM]
MODELS = {"E": BASE, "E_urban": BASE, "E_hydrology": BASE + NEW, "E_urban_hydrology": BASE + NEW}


def read_layer(root, site, points):
    path = root / f"{site}.csv"
    metadata = path.with_suffix(".json")
    info = json.loads(metadata.read_text())
    assert digest(path) == info["feature_sha256"] and coordinate_digest(points) == info["coordinate_sha256"]
    table = pd.read_csv(path, index_col="rid", float_precision="round_trip")
    assert table.index.equals(points.index) and info["rows"] == len(table)
    return table, [path, metadata]


def data_for_india(*, cohorts=None):
    ref_path = REFERENCE / "india_model_lock.json"
    ref = json.loads(ref_path.read_text())
    e = ref["models"]["E"]
    assert e["training_rows"] == N_ROWS and e["columns"] == BASE
    assert digest(WORK / e["model_path"]) == e["model_sha256"]
    x, labels, files, _, _ = load_150k(write_roster=False)
    for fetch in (sample_file, *EXTRA_FEATURES):
        frame, coords, sources = fetch("india")
        assert frame.index.equals(x.index)
        np.testing.assert_allclose(labels[["lon", "lat"]], coords, atol=1e-12, rtol=0)
        x = x.join(frame)
        files.extend(sources)
    assert all(digest(p) == ref["inputs"][p.relative_to(WORK).as_posix()] for p in files)
    x = x[BASE]
    originals = len(labels)
    assert originals == N_ROWS and labels.index.equals(x.index)
    xs, ls = [x], [labels]
    if cohorts is None:
        rosters = urban_points()
        assert set(rosters) == set(EVENTS)
        cohorts = {key: (roster, HERE / "samples" / f"{key}_labels.csv", CACHED)
                   for key, roster in rosters.items()}
    for key, (roster, label_path, feature_dir) in cohorts.items():
        assert roster.event.eq(key).all() and roster.region.nunique() == 1
        assert roster.flooded.value_counts().nunique() == 1 and roster.flooded.nunique() == 2
        table, evidence = read_layer(feature_dir, key, roster[["lon", "lat"]])
        receipt = json.loads(evidence[-1].read_text())
        assert receipt["label_sha256"] == digest(label_path) and list(table) == BASE
        xs.append(table)
        ls.append(roster[labels.columns.drop("is_original")].assign(is_original=False))
        files.extend([label_path, label_path.with_suffix(".json"), *evidence])
    assert len(ls) - 1 == len(cohorts)
    combined = pd.concat(ls, ignore_index=True)
    assert not combined.iloc[N_ROWS:][["lon", "lat"]].duplicated().any()
    files.append(ref_path)
    return pd.concat(xs, ignore_index=True), combined, files, ref


def fold_plan(labels, y, ref, *, city_groups=None, original_urban_groups=None):
    old = labels.iloc[:N_ROWS]
    old_y = y[:N_ROWS]
    incoming = np.arange(len(labels)) >= N_ROWS
    coordinates = np.deg2rad(labels[["lat", "lon"]].to_numpy())
    plan = []
    original_urban_groups = original_urban_groups or {}
    if city_groups is None:
        city_groups = {"Hyderabad": ("Hyderabad",), "Vadodara": ("Vadodara",)}
    no_basin = np.zeros(len(labels), dtype=bool)
    for name in ref["selection_regions"]:
        added_cities = original_urban_groups.get(name, ())
        test = labels.region.isin((name, *added_cities)).to_numpy()
        train = ~(test | labels.region.isin(ref["fit_exclusions"][name]).to_numpy())
        plan.append((name, test, train, no_basin if added_cities else None))

    polygons = {}
    for feature in json.loads(BOUNDARIES.read_text())["features"]:
        polygons.setdefault(feature["properties"]["MAIN_BAS"], []).append(shapely.make_valid(shape(feature["geometry"])))
    for old_test, old_train, detail in added_splits(old, old_y):
        name = detail["region"]
        test = np.r_[old_test, np.zeros(incoming.sum(), dtype=bool)]
        train = np.r_[old_train, np.ones(incoming.sum(), dtype=bool)]
        if name == "Chennai":
            test |= labels.region.eq(name).to_numpy()
        basin = detail["main_basin_id"]
        basin_shape = shapely.union_all(polygons[basin])
        same_basin = shapely.intersects_xy(basin_shape, labels.lon, labels.lat)
        plan.append((name, test, train, same_basin))

    for name, cities in city_groups.items():
        test = labels.region.isin(cities).to_numpy()
        plan.append((name, test, ~test, no_basin))
    folds = {}
    for name, test, train, same_basin in plan:
        if same_basin is not None:
            distances = BallTree(coordinates[test], metric="haversine").query(coordinates, k=1)[0][:, 0]
            nearby = distances * EARTH_RADIUS_KM <= BUFFER_KM
            train &= ~(test | same_basin | nearby)
        assert not (test & train).any() and np.bincount(y[test], minlength=2).min() >= 25
        folds[name] = (test, train)
    assert len(folds) == 8 + len(city_groups)
    assert np.max(np.sum([test for test, _ in folds.values()], axis=0)) == 1
    return folds


def revised_training(labels, folds, *, output=RESULTS / "training_changes.csv",
                     new_selection=None, replacement_eligible=None):
    # Replace equal class counts from six India training events.
    old = np.arange(len(labels)) < N_ROWS
    incoming = ~old if new_selection is None else np.asarray(new_selection, dtype=bool)
    assert incoming.shape == old.shape and not (old & incoming).any()
    holdout_events = set(labels.loc[np.any([test for test, _ in folds.values()], axis=0), "event"])
    available = old & ~labels.event.isin(holdout_events).to_numpy()
    if replacement_eligible is not None:
        available &= np.asarray(replacement_eligible, dtype=bool)
    candidates = labels.loc[available]
    events = candidates.event.value_counts().head(6).index
    dropped = []
    for target, count in labels.loc[incoming, "flooded"].value_counts().items():
        for j, event in enumerate(events):
            sample = candidates.loc[candidates.event.eq(event) & candidates.flooded.eq(target)]
            xyz = np.deg2rad(sample[["lat", "lon"]].to_numpy())
            second = BallTree(xyz, metric="haversine").query(xyz, k=2)[0][:, 1]
            n = count // len(events) + (j < count % len(events))
            ids = sample.index.to_numpy()
            assert len(ids) >= n
            dropped.extend(ids[np.lexsort((ids, second))[:n]])
    revised = old | incoming
    revised[dropped] = False
    assert old.sum() == revised.sum() == N_ROWS
    np.testing.assert_array_equal(np.bincount(labels.flooded[old]), np.bincount(labels.flooded[revised]))
    receipt = labels.assign(used_original=old, used_revised=revised)
    path = output
    encoded = receipt.loc[~old | ~revised].to_csv(index_label="rid").encode()
    if path.exists():
        assert path.read_bytes() == encoded
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(encoded)
        temporary.replace(path)
    return old, revised


def with_new_features(x, labels):
    paths = []
    for column in NEW:
        root = HYDRO / column
        table, source = read_layer(root, "india", labels.iloc[:N_ROWS][["lon", "lat"]])
        parts = [table]
        paths.extend(source)
        for event in EVENTS:
            roster = labels.loc[labels.event.eq(event), ["lon", "lat"]].reset_index(drop=True)
            sampled, source = read_layer(root, event, roster)
            paths.extend(source)
            parts.append(sampled)
        merged = pd.concat(parts, ignore_index=True)
        assert merged.index.equals(x.index)
        x = x.join(merged)
    return x, paths


def train_variant(key, x, labels, folds, frame, reference):
    cols = MODELS[key]
    y = labels.flooded.to_numpy()
    controls = pd.read_csv(PRIOR_HOLDOUTS / "india_holdout_predictions.csv.gz", float_precision="round_trip")
    fit_frame = x[cols]
    results, counts = [], []
    for name, (test, train) in folds.items():
        train = train & frame
        assert not (train & test).any()
        rid = np.flatnonzero(test)
        saved = controls.loc[controls.region.eq(name)]
        if key == "E" and len(saved) == len(rid) and np.array_equal(saved.rid, rid):
            np.testing.assert_array_equal(saved.flood, y[test])
            p = saved.score.to_numpy()
        else:
            model = estimator(15, leaf=1, columns=cols)
            model.set_params(extratreesclassifier__n_jobs=3)
            model.fit(fit_frame.loc[train], y[train])
            p = model.predict_proba(fit_frame.loc[test])[:, 1]
            del model
        results.append(pd.DataFrame(dict(rid=rid, region=name, flood=y[test], score=p)))
        counts.append(dict(model=key, fold=name, train_rows=int(train.sum()), test_rows=len(rid),
                           test_floods=int(y[test].sum()),
                           test_events=", ".join(sorted(labels.loc[test, "event"].unique()))))
        print(key, name, f"{int(train.sum()):,} training / {len(rid):,} held out", flush=True)
    points = pd.concat(results, ignore_index=True)
    assert points.rid.is_unique and len(points.region.unique()) == len(folds)
    prediction_path = RESULTS / f"{key}_india_predictions.csv.gz"
    points.to_csv(prediction_path, index=False)
    cutoff = locked_cutoff(points)
    if key == "E":
        old = reference["models"]["E"]
        checkpoint = {k: old[k] for k in ("model_path", "model_sha256")}
    else:
        fitted = estimator(15, leaf=1, columns=cols)
        fitted.set_params(extratreesclassifier__n_jobs=4)
        fitted.fit(fit_frame.loc[frame], y[frame])
        dest = RESULTS / f"{key}.joblib"
        temporary = dest.with_suffix(".tmp")
        joblib.dump(fitted, temporary, compress=3)
        temporary.replace(dest)
        checkpoint = {"model_path": dest.relative_to(WORK).as_posix(), "model_sha256": digest(dest)}
    print(key, "India-locked cutoff", cutoff, flush=True)
    return key, {
        "columns": cols, "cutoff": cutoff, "training_rows": int(frame.sum()),
        "india_predictions_sha256": digest(prediction_path), **checkpoint,
    }, counts


def lock(group):
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    x, labels, files, ref = data_for_india()
    folds = fold_plan(labels, labels.flooded.to_numpy(), ref)
    original, revised = revised_training(labels, folds)
    keys = {
        "labels": ("E", "E_urban"),
        "hydrology": ("E_hydrology", "E_urban_hydrology"),
    }[group]
    if group == "hydrology":
        x, sources = with_new_features(x, labels)
        files.extend(sources)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = [pool.submit(train_variant, key, x, labels, folds,
                               revised if "urban" in key else original, ref) for key in keys]
        completed = [job.result() for job in outputs]
    models, audit = {}, []
    for key, model, counts in completed:
        models[key] = model
        audit.extend(counts)
    audit_path = RESULTS / f"{group}_india_folds.csv"
    pd.DataFrame(audit).to_csv(audit_path, index=False)
    evidence = [*files, audit_path, BOUNDARIES, PRIOR_HOLDOUTS / "india_holdout_predictions.csv.gz",
                RESULTS / "training_changes.csv"]
    urban_counts = labels.iloc[N_ROWS:].groupby("region").size().to_dict()
    manifest = dict(selection="Maximize equally weighted holdout flood F1 on the ten Indian folds.",
                    grouping="All Chennai years together. Urban and river-basin blocks use the existing basin exclusions and a 50 km buffer.",
                    basin_source=BASIN_ASSET, new_rows=urban_counts, models=models,
                    inputs={file.relative_to(WORK).as_posix(): digest(file) for file in evidence})
    draft = RESULTS / f"{group}_lock.tmp"
    draft.write_text(json.dumps(manifest, indent=2) + "\n")
    draft.replace(RESULTS / f"{group}_lock.json")


def score():
    models = {}
    for group in ("labels", "hydrology"):
        lock_path = RESULTS / f"{group}_lock.json"
        manifest = json.loads(lock_path.read_text())
        assert all(digest(WORK / name) == sha for name, sha in manifest["inputs"].items())
        models.update(manifest["models"])
    for key, model in models.items():
        points = RESULTS / f"{key}_india_predictions.csv.gz"
        assert digest(points) == model["india_predictions_sha256"]
        assert locked_cutoff(pd.read_csv(points, float_precision="round_trip")) == model["cutoff"]
        assert digest(WORK / model["model_path"]) == model["model_sha256"]
    ref = json.loads((REFERENCE / "india_model_lock.json").read_text())
    control = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'E'").set_index("site")
    table = {}
    for site, (x, points) in external_tables(REFERENCE):
        coords = locations(site)
        for column in NEW:
            sampled, _ = read_layer(HYDRO / column, site, coords)
            assert x.index.equals(sampled.index)
            x = x.join(sampled)
        table[site] = (x, points)
    output = []
    for key, model in models.items():
        fitted = joblib.load(WORK / model["model_path"]) if key != "E" else None
        cutoff = model["cutoff"]
        for site, (x, points) in table.items():
            if key == "E":
                p = points.E_score.to_numpy()
                baseline = metrics(points.flood.to_numpy(), p, ref["models"]["E"]["cutoff"])
                np.testing.assert_allclose([baseline["accuracy"], baseline["roc_auc"], baseline["f1"]],
                                           control.loc[site, ["accuracy", "roc_auc", "f1"]].to_numpy(float),
                                           atol=1e-12, rtol=0)
            else:
                p = fitted.predict_proba(x[MODELS[key]].astype(float))[:, 1]
            points[key + "_score"] = p
            points[key + "_call"] = (p > cutoff).astype(int)
            y = points.flood.to_numpy()
            values = metrics(y, p, cutoff)
            output.append(dict(site=site, model=key, cutoff=cutoff, predictors=len(MODELS[key]),
                               actual_dry=len(y) - int(y.sum()), **values))
            print(key, site, round(values["accuracy"], 5), flush=True)
        del fitted
    result = pd.DataFrame(output)
    assert len(result) == len(SITES) * len(MODELS) and not result.duplicated(["site", "model"]).any()
    for site, (_, data) in table.items():
        verify_metrics(result.loc[result.site.eq(site)], data, models)
        columns = ["rid", "flood", *[f"{key}_{kind}" for key in models for kind in ("score", "call")]]
        data[columns].to_csv(RESULTS / f"{site}_predictions.csv.gz", index=False)
    draft = OUT.with_suffix(".tmp")
    result.to_csv(draft, index=False)
    draft.replace(OUT)
    print(result.groupby("model")[["accuracy", "roc_auc", "f1", "recall"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["labels", "hydrology", "score"])
    stage = parser.parse_args().stage
    if stage == "score":
        score()
    else:
        lock(stage)
