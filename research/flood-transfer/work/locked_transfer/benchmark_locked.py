"""Choose a model on India event holdouts, lock it, then score external labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from sys import path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
path.insert(0, str(WORK / "laos_shared"))
from extract import COLUMNS, DEFAULT_INDIA, DEFAULT_LAOS
from evaluate import add_aspect
from extract_common import ADDED, YANGON, YEOJU, yeoju_points

GROUPS = {
    2: ["elevation", "slope"],
    7: ["elevation", "slope", "aspect_east", "aspect_north", "curvature", "twi", "spi", "distance_to_river"],
}
GROUPS[11] = GROUPS[7] + ["ndvi", "land_cover", "rainfall", "soil_texture"]
GROUPS[15] = GROUPS[11] + ADDED
CATEGORIES = ["land_cover", "soil_texture"]
LEAVES = [1, 10]
CUTOFFS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_features(name, directory):
    added = pd.read_csv(directory / f"{name}.csv", index_col="rid")
    if name in ("india", "laos"):
        original = pd.read_csv(WORK / f"laos_shared/sampled/{name}.csv", index_col="rid")
        assert original.index.equals(added.index)
        frame = original.join(added)
    else:
        frame = added
    assert frame.columns.is_unique and set(frame.columns) == set(COLUMNS + ADDED)
    assert np.array_equal(frame.index, np.arange(len(frame)))
    assert np.isfinite(frame.fillna(0)).all().all()
    assert (frame.channel_fraction_1km.between(0, 1) | frame.channel_fraction_1km.isna()).all()
    assert (frame.relief_300m.ge(0) | frame.relief_300m.isna()).all()
    assert (frame.slope.between(0, 90) | frame.slope.isna()).all()
    frame["distance_to_river"] = frame["distance_to_river"].clip(upper=5_000)
    add_aspect(frame)
    print(name, "missing cells", {k: int(v) for k, v in frame.isna().sum().items() if v}, flush=True)
    return frame


def estimator(size, leaf, *, columns=None):
    columns = GROUPS[size] if columns is None else columns
    cats = [c for c in CATEGORIES if c in columns]
    quant = [c for c in columns if c not in cats]
    transforms = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), quant),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value=-1),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), cats),
    ])
    extra = ExtraTreesClassifier(
        n_estimators=400, max_features="sqrt", min_samples_leaf=leaf,
        random_state=42, class_weight="balanced", n_jobs=6,
    )
    return make_pipeline(transforms, extra)


def probability(x, y, t, size, leaf):
    return estimator(size, leaf).fit(x, y).predict_proba(t)[:, 1]


def all_thresholds(y, p):
    observed = y.astype(bool)[:, None]
    called = p[:, None] > CUTOFFS
    tp = (observed & called).sum(axis=0)
    denom = observed.sum() + called.sum(axis=0)
    return 2 * tp / denom


def summarize(y, p, cutoff):
    decision = p > cutoff
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, p)
    positives = int(y.sum())
    check = (rankdata(p)[y == 1].sum() - positives*(positives+1)/2) / (positives*(len(y)-positives))
    assert abs(auc-check) < 1e-12
    return {
        "n": len(y), "actual_flood": positives, "caught_flood": int(tp),
        "missed_flood": int(fn), "false_alarms": int(fp), "true_negatives": int(tn),
        "accuracy": float((tp + tn) / len(y)), "roc_auc": float(auc),
        "f1": float(2*tp / (2*tp + fp + fn)), "recall": float(tp / positives),
    }


def runs_for(x, y, events, cache):
    cache.mkdir(exist_ok=True, parents=True)
    names = sorted(set(events))
    # Exclude the outer event for nested validation.
    for size, cols in GROUPS.items():
        subset = x[cols]
        for leaf in LEAVES:
            for event in names:
                file = cache / f"{size}_{leaf}_{event}.npy"
                test = events == event
                if file.exists():
                    result = np.load(file)
                    assert result.shape == (int(test.sum()),)
                else:
                    result = probability(subset.loc[~test], y[~test], subset.loc[test], size, leaf)
                    partial = file.with_suffix(".tmp")
                    with partial.open("wb") as stream:
                        np.save(stream, result)
                    partial.replace(file)
                yield size, leaf, event, y[test], result


def selection(data, only=None):
    candidates, by_fit = [], {}
    for size, leaf, event, y, p in data:
        if only is None or size == only:
            by_fit.setdefault((size, leaf), {})[event] = (y, p)
    for (size, leaf), folds in by_fit.items():
        assert len(folds) >= 3
        averages = np.vstack([all_thresholds(y, p) for y, p in folds.values()]).mean(axis=0)
        tied = np.flatnonzero(np.isclose(averages, averages.max(), rtol=0, atol=1e-12))
        cutoff = float(CUTOFFS[tied[-1]])
        details = {event: summarize(y, p, cutoff) for event, (y, p) in folds.items()}
        averages = {key: float(np.mean([r[key] for r in details.values()]))
                    for key in ("accuracy", "roc_auc", "f1", "recall")}
        candidates.append(dict(size=size, min_samples_leaf=leaf, cutoff=cutoff,
                               mean=averages, by_event=details))
    return sorted(candidates, key=lambda d: (
        -round(d["mean"]["f1"], 12), -round(d["mean"]["roc_auc"], 12),
        d["size"], -d["min_samples_leaf"],
    ))


def choose(args):
    x = load_features("india", args.samples)
    source = pd.read_csv(DEFAULT_INDIA, usecols=["event", "flooded"])
    y = source.flooded.to_numpy()
    event = source.event.to_numpy()
    assert np.array_equal(np.bincount(y), [16_000, 16_000]) and len(x) == len(y)
    assert source.groupby("event").size().eq(8000).all()
    runs = []
    for size, leaf, name, label, p in runs_for(x, y, event, args.out/"india_predictions"):
        print(size, leaf, name, round(roc_auc_score(label, p), 4), flush=True)
        runs.append((size, leaf, name, label, p))
    ranking = selection(runs)
    print("India candidate ranking by mean event F1:", flush=True)
    for d in ranking:
        print(d["size"], d["min_samples_leaf"], d["cutoff"], d["mean"], flush=True)
    winner = ranking[0]
    reference = next(d for d in ranking if d["size"] == (11 if winner["size"] != 11 else 15))
    selected = {"selected": winner, "comparison": reference}
    for key, fit in selected.items():
        fit["features"] = GROUPS[fit["size"]]
        clf = estimator(fit["size"], fit["min_samples_leaf"]).fit(x[fit["features"]], y)
        model_path = args.out / f"{key}.joblib"
        joblib.dump(clf, model_path, compress=3)
        fit["model_sha256"] = digest(model_path)
    manifest = {
        "method": "Mean flood F1 across four India leave-one-event-out predictions",
        "cutoff_grid": CUTOFFS.tolist(),
        "version": sklearn.__version__,
        "source_sha256": digest(DEFAULT_INDIA),
        "india_base_sha256": digest(WORK / "laos_shared/sampled/india.csv"),
        "india_added_sha256": digest(args.samples / "india.csv"),
        "fit": selected,
        "ranking": ranking,
    }
    part = args.out / "selection.part"
    part.write_text(json.dumps(manifest, indent=2) + "\n")
    part.replace(args.out/"locked_selection.json")
    print("Locked selection SHA-256:", digest(args.out/"locked_selection.json"), flush=True)
    pd.DataFrame([
        dict(size=d["size"], min_samples_leaf=d["min_samples_leaf"], cutoff=d["cutoff"], **d["mean"])
        for d in ranking
    ]).to_csv(args.out/"india_candidate_scores.csv", index=False)
    pd.DataFrame([
        dict(size=d["size"], min_samples_leaf=d["min_samples_leaf"], cutoff=d["cutoff"], event=ev, **scores)
        for d in ranking for ev, scores in d["by_event"].items()
    ]).to_csv(args.out/"india_event_scores.csv", index=False)


def labels_for(place):
    if place == "laos":
        source = pd.read_csv(DEFAULT_LAOS, usecols=["flood"])
        assert np.array_equal(source.flood.value_counts().sort_index(), [194, 194])
        return source.flood.to_numpy()
    if place == "yangon":
        source = pd.read_csv(YANGON, usecols=["flood_condition"])
        y = source.flood_condition.map({"Flood": 1, "Non-Flood": 0}).to_numpy()
        assert np.array_equal(np.bincount(y), [67, 183])
        return y
    source = yeoju_points(YEOJU, verify_labels=True)
    y = source.flood.to_numpy()
    assert np.array_equal(np.bincount(y), [154077, 154077])
    return y


def test_external(args):
    manifest = json.loads((args.out/"locked_selection.json").read_text())
    print("Using locked selection SHA-256:", digest(args.out/"locked_selection.json"), flush=True)
    fitted = []
    for tag, d in manifest["fit"].items():
        model_path = args.out/f"{tag}.joblib"
        assert digest(model_path) == d["model_sha256"]
        fitted.append((tag, d, joblib.load(model_path)))
    scores = []
    for place in args.places:
        x = load_features(place, args.samples)
        y = labels_for(place)
        assert len(x) == len(y)
        predictions = pd.DataFrame({"rid": x.index, "flood": y})
        for tag, d, model in fitted:
            p = model.predict_proba(x[d["features"]])[:, 1]
            predictions[tag] = p
            result = summarize(y, p, d["cutoff"])
            scores.append(dict(place=place, fit=tag, features=d["size"], cutoff=d["cutoff"], **result))
            print(scores[-1], flush=True)
        predictions.to_csv(args.out/f"{place}_predictions.csv.gz", index=False)
    pd.DataFrame(scores).to_csv(args.out/"external_scores.csv", index=False)


if __name__ == "__main__":
    assert sklearn.__version__ == "1.8.0"
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "test"])
    parser.add_argument("--samples", type=Path, default=HERE/"sampled")
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--places", nargs="+", choices=["laos", "yangon", "yeoju"], default=["laos", "yangon", "yeoju"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"select": choose, "test": test_external}[args.stage](args)
