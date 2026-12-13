"""Compare A with a 48-row Wainganga swap and an India-only cutoff lock."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
ARTIFACTS = HERE / "a_refit"
ORIGINAL = WORK / "river_predictor_trial/results"
BENCHMARK = WORK / "india_def_150k/results"
SITES = ("laos", "yeoju", "england", "sao_paulo")
EVENT = "wainganga_2022"
REFIT = "A_Wainganga"
OUTPUT = WORK.parent / "outputs/india_150k_A_Wainganga_4_sites.csv"

sys.path.insert(0, str(BENCHMARK.parent))
from run_def import BASE, OUT as BASELINE_METRICS, load_test
from run_trial import CUTOFFS, all_thresholds, digest, estimator, load_150k, metrics, sample_file
from no_annual_rain import verify_metrics
import sklearn


def save_csv(data, path):
    pending = path.with_suffix(".tmp")
    data.to_csv(pending, index=False, compression="gzip" if path.suffix == ".gz" else None)
    pending.replace(path)


def save_lock(config, artifact_dir):
    path = artifact_dir / "india_cutoff_lock.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(config, indent=2) + "\n")
    pending.replace(path)
    return path


def change_cohort(original):
    x, labels, sources, _, _ = load_150k(write_roster=False)
    rivers, coordinates, extra_sources = sample_file("india")
    sources.extend(extra_sources)
    assert len(x) == 150_000 and x.index.equals(labels.index) and x.index.equals(rivers.index)
    np.testing.assert_allclose(labels[["lon", "lat"]], coordinates, rtol=0, atol=1e-12)
    assert all(digest(path) == original["inputs"][path.relative_to(WORK).as_posix()] for path in sources)
    x = x.join(rivers)[BASE].astype(float)
    y = labels.flooded.to_numpy()
    assert np.count_nonzero(y) == 75_000

    paired_path = HERE / "matched_wainganga_samples.csv"
    p = pd.read_csv(paired_path, float_precision="round_trip")
    assert len(p) == 48 and p.event.eq(EVENT).all() and p.pair_id.nunique() == 24
    assert p.groupby("pair_id").flooded.agg(lambda ys: sorted(ys) == [0, 1]).all()
    assert p.loc[p.flooded.eq(1), "usable_flood_label"].eq(True).all()
    assert p.loc[p.flooded.eq(0), "radar_2022-07-14_orbit92_dry"].ge(.70).all()
    assert p.loc[p.flooded.eq(0), "primary_dry_fraction"].ge(.80).all()
    assert p.flooded.value_counts().to_dict() == {0: 24, 1: 24}
    assert not p.duplicated(["lon", "lat"]).any()
    old_coordinates = set(zip(labels.lon.round(7), labels.lat.round(7), strict=True))
    assert not any(pair in old_coordinates for pair in zip(p.lon.round(7), p.lat.round(7), strict=True))

    # Reuse the baseline definitions for flat-cell aspect and river distance.
    values = p[BASE].astype(float).copy()
    values.loc[p.slope.eq(0), ["aspect_east", "aspect_north"]] = 0.0
    values["distance_to_river"] = values.distance_to_river.clip(upper=5000)
    assert np.isfinite(values.to_numpy()).all()
    rng = np.random.default_rng(42)
    original_event = labels.event.eq(EVENT)
    assert original_event.sum() == 4000 and labels.loc[original_event, "flooded"].sum() == 2000
    audit = []
    for klass in (0, 1):
        rows = labels.index[original_event & labels.flooded.eq(klass)].to_numpy()
        removed = np.sort(rng.choice(rows, size=24, replace=False))
        added = p.index[p.flooded.eq(klass)]
        old = labels.loc[removed, ["lon", "lat"]]
        audit.append(pd.DataFrame(dict(rid=removed, event=EVENT, flooded=klass, pair_id=p.loc[added, "pair_id"].to_numpy(),
                                       removed_lon=old.lon.to_numpy(), removed_lat=old.lat.to_numpy(),
                                       added_lon=p.loc[added, "lon"].to_numpy(), added_lat=p.loc[added, "lat"].to_numpy())))
        x.loc[removed, BASE] = values.loc[added, BASE].to_numpy()
    swap = ARTIFACTS / "wainganga_row_swaps.csv"
    save_csv(pd.concat(audit, ignore_index=True).sort_values("rid"), swap)
    sources.extend([paired_path, swap])
    return x, labels, y, sources


def lock_india(x, labels, y, sources, original, *, artifact_dir=ARTIFACTS, name=REFIT, design=None):
    archive = ORIGINAL / "india_holdout_predictions.csv.gz"
    old_scores_path = ORIGINAL / "india_holdout_scores.csv"
    prior = pd.read_csv(archive, float_precision="round_trip").query("model_key == 'add'").sort_values("rid")
    old_metrics = pd.read_csv(old_scores_path).query("model_key == 'add'").set_index("region")
    rounds, f1, row_counts = [], [], {}
    for region in original["selection_regions"]:
        test = labels.region.eq(region).to_numpy()
        train = ~test & ~labels.region.isin(original["fit_exclusions"][region]).to_numpy()
        kept = prior.loc[prior.region.eq(region)]
        assert train[:original["models"]["add"]["training_rows"]].sum() == old_metrics.loc[region, "training_rows"]
        np.testing.assert_array_equal(kept.rid, np.flatnonzero(test))
        np.testing.assert_array_equal(kept.flood, y[test])
        print(f"Fitting the {region} holdout with {train.sum():,} India training rows", flush=True)
        model = estimator(15, leaf=1, columns=BASE).fit(x.loc[train], y[train])
        p = model.predict_proba(x.loc[test])[:, 1]
        del model
        rounds.append(pd.DataFrame(dict(rid=kept.rid, region=region, flood=y[test],
                                        baseline_score=kept.score, score=p)))
        f1.append(all_thresholds(y[test], p))
        row_counts[region] = int(train.sum())
        print(f"Scored {test.sum():,} held-out Indian rows in {region}", flush=True)
    mean_f1 = np.mean(f1, axis=0)
    cutoff_index = np.flatnonzero(np.isclose(mean_f1, mean_f1.max(), rtol=0, atol=1e-12))[-1]
    cutoff = float(CUTOFFS[cutoff_index])
    sweep = artifact_dir / "india_cutoff_search.csv"
    predictions = artifact_dir / "india_holdout_predictions.csv.gz"
    report = artifact_dir / "india_holdout_metrics.csv"
    save_csv(pd.DataFrame(dict(cutoff=CUTOFFS, mean_flood_f1=mean_f1)), sweep)
    held_out = pd.concat(rounds, ignore_index=True)
    save_csv(held_out, predictions)
    india_metrics = []
    for region, fold in held_out.groupby("region", sort=False):
        for model_name, column, threshold in (("A", "baseline_score", original["models"]["add"]["cutoff"]),
                                               (name, "score", cutoff)):
            train_rows = int(old_metrics.loc[region, "training_rows"]) if model_name == "A" else row_counts[region]
            india_metrics.append(dict(region=region, model=model_name, cutoff=threshold, training_rows=train_rows,
                                      **metrics(fold.flood.to_numpy(), fold[column].to_numpy(), threshold)))
    save_csv(pd.DataFrame(india_metrics), report)
    sources.extend([archive, old_scores_path, sweep, predictions, report])
    cohort_design = design if design is not None else dict(replacement_rows=48,
        row_replacement="Seed 42, 24 random rows per class drawn from the original Wainganga event.")
    manifest = dict(training_rows=len(y), training_floods=int(y.sum()), **cohort_design,
                    predictors=BASE, sklearn=sklearn.__version__, n_estimators=400, random_state=42,
                    min_samples_leaf=1, max_features="sqrt", cutoff=cutoff,
                    mean_india_f1=float(mean_f1[cutoff_index]), cutoff_rule=original["cutoff_rule"],
                    selection_regions=original["selection_regions"], fit_exclusions=original["fit_exclusions"],
                    original_A=original["models"]["add"],
                    inputs={path.relative_to(WORK).as_posix(): digest(path) for path in sources})
    path = save_lock(manifest, artifact_dir)
    print(f"Locked cutoff {cutoff:.2f} from India holdouts. Fitting full {len(y):,}-row model", flush=True)
    return path


def compare(fitted, lock_path, *, artifact_dir=ARTIFACTS, model_name=REFIT, output=OUTPUT):
    lock = json.loads(lock_path.read_text())
    assert list(fitted.feature_names_in_) == lock["predictors"] == BASE
    assert all(digest(WORK / file) == check for file, check in lock["inputs"].items())
    baseline = pd.read_csv(BASELINE_METRICS, float_precision="round_trip").query("model == 'A'").set_index("site")
    configs = {"A": lock["original_A"], model_name: {"cutoff": lock["cutoff"]}}
    rows, changes, diagnostics = [], [], []
    for site in SITES:
        x, data = load_test(site)
        y = data.flood.to_numpy()
        assert len(x) == len(data) == baseline.loc[site, "n"]
        np.testing.assert_array_equal(x.index, data.rid)
        data["A_score"] = data.prior_score
        data[f"{model_name}_score"] = fitted.predict_proba(x[BASE])[:, 1]
        results = []
        for name, config in configs.items():
            p = data[f"{name}_score"].to_numpy()
            threshold = config["cutoff"]
            data[f"{name}_call"] = p > threshold
            record = metrics(y, p, threshold)
            if name == "A":
                np.testing.assert_allclose(list(record.values()), baseline.loc[site, list(record)].to_numpy(float),
                                           rtol=0, atol=1e-12)
            results.append(dict(site=site, model=name, cutoff=threshold, actual_dry=int((y == 0).sum()), **record))
        a, b = data.A_call.to_numpy(), data[f"{model_name}_call"].to_numpy()
        wet = y == 1
        changes.append(dict(site=site, newly_caught=int((wet & ~a & b).sum()),
                            newly_missed=int((wet & a & ~b).sum()), gained_false_alarms=int((~wet & ~a & b).sum()),
                            removed_false_alarms=int((~wet & a & ~b).sum())))
        table = pd.DataFrame(results)
        verify_metrics(table, data, configs)
        threshold = configs["A"]["cutoff"]
        diagnostics.append(dict(site=site, cutoff=threshold, **metrics(y, data[f"{model_name}_score"].to_numpy(), threshold)))
        save_csv(data.drop(columns="prior_score"), artifact_dir / f"{site}_predictions.csv.gz")
        rows.extend(results)
        print(site, f"{results[0]['accuracy']:.4%} → {results[1]['accuracy']:.4%}", flush=True)
    save_csv(pd.DataFrame(changes), artifact_dir / "changed_calls.csv")
    save_csv(pd.DataFrame(diagnostics), artifact_dir / "refit_at_original_cutoff.csv")
    save_csv(pd.DataFrame(rows), output)


def main():
    assert sklearn.__version__ == "1.8.0"
    ARTIFACTS.mkdir(exist_ok=True)
    reference_path = ORIGINAL / "india_model_lock.json"
    original = json.loads(reference_path.read_text())
    baseline = original["models"]["add"]
    assert baseline["columns"] == BASE and baseline["training_rows"] == 150_000 and baseline["cutoff"] == .24
    assert digest(WORK / baseline["model_path"]) == baseline["model_sha256"]
    x, labels, y, sources = change_cohort(original)
    lock = lock_india(x, labels, y, [*sources, reference_path], original)
    model = estimator(15, leaf=1, columns=BASE).fit(x, y)
    compare(model, lock)


if __name__ == "__main__":
    main()
