"""Lock a balanced-accuracy cutoff for revised E and rescore the six requested sites."""
import argparse
import json

import numpy as np
import pandas as pd

from run_verified import KEY, OUT, REFERENCE, RESULTS, WORK, digest, metrics
from india_cutoffs import cutoff_sweep
from no_annual_rain import verify_metrics

TEST_SITES = ("yom", "sylhet", "yangon", "italy", "demak", "busan")
BALANCED_KEY = "E_verified_urban_balanced"
INDIA_POINTS = RESULTS / "india_holdout_predictions.csv.gz"
INDIA_LOCK = RESULTS / "india_lock.json"
BALANCED_LOCK = RESULTS / "india_balanced_cutoff_lock.json"
SCORE_OUTPUT = OUT.with_name("india_150k_E_verified_urban_balanced_cutoff_6_sites.csv")


def lock():
    prior = json.loads(INDIA_LOCK.read_text())
    assert digest(INDIA_POINTS) == prior["inputs"][INDIA_POINTS.relative_to(WORK).as_posix()]
    india = pd.read_csv(INDIA_POINTS, float_precision="round_trip")
    assert india.rid.is_unique and india.region.unique().tolist() == prior["folds"]
    assert india.groupby("region").flood.nunique().eq(2).all()
    assert india.score.between(0, 1).all()
    sweep = cutoff_sweep(india).set_index("cutoff")
    best = np.isclose(sweep.mean_balanced_accuracy, sweep.mean_balanced_accuracy.max(), rtol=0, atol=1e-12)
    cutoff = float(sweep.loc[best].index.max())
    previous = prior["model"]["cutoff"]
    assert np.isclose(sweep.loc[previous, "mean_f1"], sweep.mean_f1.max(), rtol=0, atol=1e-12)
    settings = {
        "rule": "Maximize mean balanced accuracy, weighting the 11 Indian holdouts equally. "
                "Choose the higher cutoff in a tie. Predict flood when score > cutoff.",
        "grid": {"first": float(sweep.index.min()), "last": float(sweep.index.max()), "step": .01},
        "india_folds": india.groupby("region", sort=False).size().to_dict(),
        "model": prior["model"],
        "cutoff": cutoff,
        "india_mean_scores": {
            "prior_f1_cutoff": sweep.loc[previous].to_dict(),
            "balanced_accuracy_cutoff": sweep.loc[cutoff].to_dict(),
        },
        "inputs": {path.relative_to(WORK).as_posix(): digest(path) for path in (INDIA_LOCK, INDIA_POINTS)},
    }
    draft = BALANCED_LOCK.with_suffix(".tmp")
    draft.write_text(json.dumps(settings, indent=2) + "\n")
    draft.replace(BALANCED_LOCK)
    print(f"Locked {cutoff:.2f} on {len(india):,} points from {len(settings['india_folds'])} Indian holdouts.")
    print(sweep.loc[[previous, cutoff]].to_string())


def score():
    settings = json.loads(BALANCED_LOCK.read_text())
    assert all(digest(WORK / path) == sha for path, sha in settings["inputs"].items())
    original = json.loads((REFERENCE / "india_model_lock.json").read_text())["models"]["E"]
    models = {"E": original, KEY: settings["model"], BALANCED_KEY: {"cutoff": settings["cutoff"]}}
    archive = pd.read_csv(OUT, float_precision="round_trip").set_index(["site", "model"])
    records = []
    for site in TEST_SITES:
        points = pd.read_csv(RESULTS / f"{site}_predictions.csv.gz", float_precision="round_trip")
        assert points.rid.is_unique and set(points.flood) == {0, 1}
        y = points.flood.to_numpy()
        points[BALANCED_KEY + "_score"] = points[KEY + "_score"]
        points[BALANCED_KEY + "_call"] = (points[BALANCED_KEY + "_score"] > settings["cutoff"]).astype(int)
        site_rows = []
        for key, model in models.items():
            cutoff = model["cutoff"]
            values = metrics(y, points[key + "_score"].to_numpy(), cutoff)
            if key != BALANCED_KEY:
                np.testing.assert_allclose(archive.loc[(site, key), list(values)].to_numpy(float),
                                           list(values.values()), rtol=0, atol=1e-12)
            site_rows.append(dict(site=site, model=key, cutoff=cutoff, predictors=len(settings["model"]["columns"]),
                                  actual_dry=len(y) - int(y.sum()), **values))
        table = pd.DataFrame(site_rows)
        verify_metrics(table, points, models)
        records.append(table)
    comparison = pd.concat(records, ignore_index=True)
    draft = SCORE_OUTPUT.with_suffix(".tmp")
    comparison.to_csv(draft, index=False)
    draft.replace(SCORE_OUTPUT)
    print(comparison.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "f1", "recall"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    {"lock": lock, "score": score}[parser.parse_args().stage]()
