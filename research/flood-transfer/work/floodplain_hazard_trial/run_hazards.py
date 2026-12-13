"""Compare the 17-predictor fit with three additional flood-model inputs."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

from sample_hazards import COLUMNS, SAMPLED

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BASELINE = WORK / "river_predictor_trial/results"
RESULTS = HERE / "results"
sys.path.insert(0, str(BASELINE.parent))
from run_trial import FEATURES, digest, india_comparison, sample_file, score_external
from verify_trial import verify_external, verify_india

FEATURE_SETS = {"baseline": FEATURES["add"], "hazards": FEATURES["add"] + COLUMNS}
NAMES = {"baseline": "17 river and terrain predictors", "hazards": "20 including floodplain and modeled depths"}
SAMPLERS = (sample_file, partial(sample_file, directory=SAMPLED, columns=COLUMNS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score", "verify"])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    common = dict(reference=BASELINE, reference_key="add", results=RESULTS)
    if args.stage == "lock":
        india_comparison(feature_sets=FEATURE_SETS, names=NAMES, samplers=SAMPLERS, replaced=(), **common)
    elif args.stage == "score":
        score_external(samplers=SAMPLERS, **common)
    else:
        lock = json.loads((RESULTS / "india_model_lock.json").read_text())
        assert all(digest(WORK / file) == checksum for file, checksum in lock["inputs"].items())
        verify_india(lock, results=RESULTS, features=FEATURE_SETS)
        verify_external(lock, **common)
        print("Verified both model locks and the 16 external comparisons.")
