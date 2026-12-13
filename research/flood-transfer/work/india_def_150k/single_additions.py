"""Evaluate three single-feature additions to A on the same India cohort."""
import argparse
import json

import pandas as pd

from aspect_curvature import score_variants
from run_def import (
    BASE, DENSITY, EXTRA, OUT as PRIOR_SCORES, PRIOR, RESULTS as PRIOR_RESULTS,
    SAMPLERS, SOIL, WATER, WORK, digest, india_comparison, sample_file, verify_india,
)

RESULTS = PRIOR_RESULTS / "single_additions"
OUT = WORK.parent / "outputs/india_150k_A_single_additions_10_sites.csv"
ADDITIONS = {"A_water": WATER, "A_drainage": DENSITY, "A_soil": SOIL}
VARIANTS = {"baseline": BASE, **{key: BASE + [layer] for key, layer in ADDITIONS.items()}}
NAMES = {
    "baseline": "A - original 17",
    "A_water": "A plus distance to permanent water",
    "A_drainage": "A plus drainage density",
    "A_soil": "A plus topsoil saturated hydraulic conductivity",
}


def locked_models():
    path = "india_model_lock.json"
    lock = json.loads((RESULTS / path).read_text())
    parent = json.loads((PRIOR_RESULTS / path).read_text())
    for field in ("fit_exclusions", "selection_regions", "cutoff_rule"):
        assert lock[field] == parent[field]
    assert lock["models"]["baseline"] == parent["models"]["baseline"]
    assert set(lock["models"]) == set(VARIANTS)
    for file, sha in lock["inputs"].items():
        assert digest(WORK / file) == sha
        assert parent["inputs"][file] == sha
    verify_india(lock, features=VARIANTS, results=RESULTS)
    return {"A": lock["models"]["baseline"], **{key: lock["models"][key] for key in ADDITIONS},
            "E": parent["models"]["E"]}


def fit():
    import sklearn

    assert sklearn.__version__ == "1.8.0"
    RESULTS.mkdir(exist_ok=True)
    samplers = (sample_file, EXTRA, SAMPLERS["water"], SAMPLERS["density_scaled"], SAMPLERS["soil"])
    india_comparison(reference=PRIOR, reference_key="add", feature_sets=VARIANTS, names=NAMES,
                     samplers=samplers, results=RESULTS, replaced=())
    locked_models()


def score():
    models = locked_models()
    prior = pd.read_csv(PRIOR_SCORES, float_precision="round_trip").query(
        "model in ['A', 'E'] and site not in ['oman', 'shebelle']")
    score_variants(models, ADDITIONS, 18, prior, PRIOR_RESULTS, RESULTS, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    {"lock": fit, "score": score}[parser.parse_args().stage]()
