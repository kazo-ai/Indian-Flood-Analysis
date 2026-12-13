"""Fit A with permanent-water distance and drainage density added together."""
import argparse
import json

import pandas as pd

from aspect_curvature import score_variants
from run_def import (
    BASE, DENSITY, EXTRA, PRIOR, RESULTS as DEF_RESULTS, SAMPLERS, WATER, WORK,
    digest, india_comparison, sample_file, verify_india,
)
from single_additions import OUT as SINGLE_SCORES, RESULTS as SINGLE_RESULTS

RESULTS = DEF_RESULTS / "water_and_drainage"
OUT = WORK.parent / "outputs/india_150k_A_water_and_drainage_10_sites.csv"
NEW_MODEL = "A_water_drainage"
VARIANTS = {"baseline": BASE, NEW_MODEL: BASE + [WATER, DENSITY]}
NAMES = {"baseline": "A - original 17", NEW_MODEL: "A plus water distance and drainage density"}
COMPARATORS = ("A", "A_water", "A_drainage", "E")


def verify_lock():
    path = "india_model_lock.json"
    lock = json.loads((RESULTS / path).read_text())
    singles = json.loads((SINGLE_RESULTS / path).read_text())
    original = json.loads((DEF_RESULTS / path).read_text())
    for field in ("fit_exclusions", "selection_regions", "cutoff_rule"):
        assert lock[field] == singles[field] == original[field]
    assert lock["models"]["baseline"] == singles["models"]["baseline"] == original["models"]["baseline"]
    assert set(lock["models"]) == set(VARIANTS)
    for file, sha in lock["inputs"].items():
        assert digest(WORK / file) == sha == singles["inputs"][file]
    verify_india(lock, features=VARIANTS, results=RESULTS)
    return {"A": lock["models"]["baseline"], "A_water": singles["models"]["A_water"],
            "A_drainage": singles["models"]["A_drainage"], NEW_MODEL: lock["models"][NEW_MODEL],
            "E": original["models"]["E"]}


def fit():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    RESULTS.mkdir(exist_ok=True)
    india_comparison(reference=PRIOR, reference_key="add", feature_sets=VARIANTS, names=NAMES,
                     samplers=(sample_file, EXTRA, SAMPLERS["water"], SAMPLERS["density_scaled"]),
                     results=RESULTS, replaced=())
    verify_lock()


def score():
    models = verify_lock()
    prior = pd.read_csv(SINGLE_SCORES, float_precision="round_trip")
    score_variants(models, (NEW_MODEL,), 19, prior.loc[prior.model.isin(COMPARATORS)],
                   SINGLE_RESULTS, RESULTS, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    {"lock": fit, "score": score}[parser.parse_args().stage]()
