"""Predictor concepts documented in the ten retained external studies."""

import json

from dashboard.data_sources import DATA, MODEL_MANIFEST

STUDIES = json.loads((DATA / "external_predictor_audit.json").read_text())
A_INPUTS, E_INPUTS = (
    set(MODEL_MANIFEST["models"][model]["columns"]) - {"aspect_north"} for model in ("A", "E")
)
RELEASED_INPUTS = A_INPUTS | E_INPUTS
STUDY_INPUTS = {concept for study in STUDIES for concept in study["inputs"]}


def study_counts(study):
    inputs = set(study["inputs"])
    return {
        "Study inputs": len(inputs),
        "In A": len(inputs & A_INPUTS),
        "In E": len(inputs & E_INPUTS),
        "In either": len(inputs & RELEASED_INPUTS),
        "Outside both": len(inputs - RELEASED_INPUTS),
    }
