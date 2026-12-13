"""Fit the two original Extra Trees configurations on one verified 200k Indian roster."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from audit import xy
from design import TARGET_PAIRS

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK / "india_a_tuning"), str(WORK / "india_def_150k")]
from experiment import prepare, write_csv, write_json
from india_cutoffs import cutoff_sweep
from run_def import BASE, EXTRA, FEATURES, OUT, SAMPLERS, digest, load_test, locations, metrics
from run_trial import estimator, load_150k, sample_file
from sample_rivers import ROSTERS

SITE_ORDER = ("laos", "yeoju", "england", "sao_paulo")
PAPER = {"laos": .957, "yeoju": .8492935350506565, "england": .80, "sao_paulo": .7248}
EXT_CSV = WORK.parent / "outputs/india_200k_terrain_A_E_four_sites.csv"
LOCK = HERE / "india_model_lock.json"
SUPPLEMENT = HERE / "terrain_supplement.csv.gz"
MODELS = {"A": FEATURES["baseline"], "E": FEATURES["E"]}
SELECTION_REGIONS = ("Assam", "Bihar", "Kerala")


def load_data():
    x, y, folds, points, a, design = prepare()
    _, labels, _, _, _ = load_150k(write_roster=False)
    assert np.array_equal(y, labels.flooded.to_numpy())
    reference = json.loads((WORK / "india_def_150k/results/india_model_lock.json").read_text())
    ownership = {"A": a, "E": reference["models"]["E"]}
    records = dict(design["inputs"])
    for sampler in (EXTRA, *(SAMPLERS[key] for key in ("water", "density_scaled", "soil"))):
        block, coordinates, paths = sampler("india")
        np.testing.assert_allclose(labels[["lon", "lat"]], coordinates, atol=1e-12, rtol=0)
        for path in paths:
            name = path.relative_to(WORK).as_posix()
            records[name] = digest(path)
            assert records[name] == reference["inputs"][name]
        assert x.index.equals(block.index)
        x = x.join(block)
    assert all(digest(WORK / c["model_path"]) == c["model_sha256"] for c in ownership.values())
    extra = pd.read_csv(SUPPLEMENT, float_precision="round_trip")
    assert extra.groupby("profile").size().to_dict() == {p: 2*n for p, n in TARGET_PAIRS.items()}
    assert extra.groupby(["profile", "pair"]).flooded.agg(["size", "sum"]).eq([2, 1]).all().all()
    existing = pd.MultiIndex.from_frame(labels[["lon", "lat"]].round(7))
    added = pd.MultiIndex.from_frame(extra[["lon", "lat"]].round(7))
    assert len(existing) + len(added) == 200_000 and added.is_unique and not added.isin(existing).any()
    assert np.isfinite(extra[x.columns].to_numpy()).all()
    ins = x.columns.to_list()
    records[SUPPLEMENT.relative_to(WORK).as_posix()] = digest(SUPPLEMENT)
    combined_x = pd.concat([x, extra[ins]], ignore_index=True)
    return combined_x, np.r_[y, extra.flooded.to_numpy()], labels, extra, folds, points, ownership, records


def expanded_splits(labels, extra, folds):
    all_basin_rows = []
    for file in ROSTERS[1:]:
        cols = pd.read_csv(WORK / file, nrows=0).columns
        if "hydrobasins_main_basin" in cols:
            all_basin_rows.append(pd.read_csv(WORK / file, usecols=["event", "hydrobasins_main_basin"]))
    source_basin = pd.concat(all_basin_rows).drop_duplicates()
    extra_xy = xy(extra)
    for region, (test, train) in folds.items():
        if region not in SELECTION_REGIONS:
            continue
        events = set(labels.loc[~train, "event"])
        basins = source_basin.loc[source_basin.event.isin(set(labels.loc[test, "event"])), "hydrobasins_main_basin"]
        dist, _ = cKDTree(xy(labels.loc[test])).query(extra_xy)
        valid = ~(extra.event.isin(events) | extra.main_basin.isin(basins) | (dist < 50_000))
        # Exclude both members if either falls inside the holdout buffer.
        valid = valid.groupby([extra.profile, extra.pair]).transform("all").to_numpy()
        yield region, np.r_[test, np.zeros(len(extra), dtype=bool)], np.r_[train, valid]


def fit_fold(key, region, x, y, test, train):
    assert not (test & train).any()
    cfg = estimator(15, leaf=1, columns=MODELS[key]).set_params(extratreesclassifier__n_jobs=4)
    s = cfg.fit(x.loc[train, MODELS[key]], y[train]).predict_proba(x.loc[test, MODELS[key]])[:, 1]
    print(key, region, int(train.sum()), int(test.sum()), flush=True)
    return pd.DataFrame(dict(model=key, region=region, rid=np.flatnonzero(test), flood=y[test], score=s))


def lock():
    x, y, original, extra, folds, points, ownership, inputs = load_data()
    splits = list(expanded_splits(original, extra, folds))
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(fit_fold, key, region, x, y, test, train) for key in MODELS for region, test, train in splits]
        pred = pd.concat([task.result() for task in tasks], ignore_index=True)
    cutoffs, receipts = {}, []
    original_selection = points.loc[points.region.isin(SELECTION_REGIONS)]
    for key, fold in pred.groupby("model", sort=False):
        np.testing.assert_array_equal(fold[["rid", "flood"]], original_selection[["rid", "flood"]])
        sweep = cutoff_sweep(fold)
        best = sweep.loc[np.isclose(sweep.mean_f1, sweep.mean_f1.max(), rtol=0, atol=1e-12)]
        cutoffs[key] = float(best.cutoff.max())
        receipts.append(sweep.assign(model=key))
    write_csv(pred, HERE / "india_holdout_predictions.csv.gz")
    write_csv(pd.concat(receipts, ignore_index=True), HERE / "india_cutoff_search.csv")
    for name in ("india_holdout_predictions.csv.gz", "india_cutoff_search.csv"):
        path = HERE / name
        inputs[path.relative_to(WORK).as_posix()] = digest(path)
    write_json(dict(rows=len(y), verified_extra_by_profile=extra.groupby("profile").size().to_dict(), inputs=inputs,
                    models=ownership, cutoffs=cutoffs, original_india_fold_rows={r: int(t.sum()) for r, t, _ in splits},
                    cutoff_rule="Maximize mean flood F1 on original Assam, Bihar and Kerala holdouts. Larger cutoff breaks ties."), LOCK)
    print("India-only locked cutoffs", cutoffs, flush=True)


def score():
    settings = json.loads(LOCK.read_text())
    assert all(digest(WORK / p) == value for p, value in settings["inputs"].items())
    x, y, _, _, _, _, ownership, _ = load_data()
    archive = pd.read_csv(OUT).query("site in @SITE_ORDER and model in ['A','E']")
    rows = []
    for key, features in MODELS.items():
        model = estimator(15, leaf=1, columns=features).fit(x[features], y)
        cutoff = settings["cutoffs"][key]
        for site in SITE_ORDER:
            other_x, reference = load_test(site)
            if key == "E":
                coords = locations(site)
                for sampler in SAMPLERS.values():
                    other_x = other_x.join(sampler(site, locations=coords)[0])
            score = model.predict_proba(other_x[features].astype(float))[:, 1]
            labels = reference.flood.to_numpy()
            record = metrics(labels, score, cutoff)
            rows.append(dict(site=site, model=key + "_200k", cutoff=cutoff, predictors=17 if key == "A" else 19,
                             actual_dry=int((labels == 0).sum()), **record))
            file = HERE / f"{key}_{site}_200k_predictions.csv.gz"
            write_csv(reference.assign(score=score, call=score > cutoff), file)
            print(site, key, round(record["accuracy"], 6), flush=True)
        checkpoint = HERE / f"{key}_200k.joblib"
        tmp = checkpoint.with_suffix(".tmp")
        joblib.dump(model, tmp, compress=3)
        tmp.replace(checkpoint)
    combined = pd.concat([archive, pd.DataFrame(rows)], ignore_index=True)
    assert len(combined) == 16
    write_csv(combined.assign(paper_accuracy=combined.site.map(PAPER)), EXT_CSV)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "score"))
    (lock if cli.parse_args().stage == "lock" else score)()
