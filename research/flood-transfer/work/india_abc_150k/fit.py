"""Lock a 150k India variant against the verified 17-family baseline."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PRIOR = WORK / "river_predictor_trial/results"
SAMPLES = HERE / "sampled"
RESULTS = HERE / "results"
sys.path[:0] = [str(WORK / "yangon/sklearn18"), str(PRIOR.parent)]

import sklearn
from run_trial import FEATURES, digest, india_comparison, sample_file
from verify_trial import verify_india

NEW = ["stream_order", "curve_number"]
BASE = FEATURES["add"]
VARIANTS = {
    "baseline": BASE,
    "B": [col for col in BASE if col != "rainfall"],
    "C": BASE + NEW,
}
NAMES = {
    "baseline": "A - original 17",
    "B": "B - remove annual rainfall",
    "C": "C - add Strahler order and runoff Curve Number",
}
EXTRA = partial(sample_file, directory=SAMPLES, columns=NEW)


def check_lock(key):
    path = RESULTS / key
    lock = json.loads((path / "india_model_lock.json").read_text())
    assert all(digest(WORK / p) == h for p, h in lock["inputs"].items())
    verify_india(lock, features=VARIANTS, results=path)
    assert lock["models"]["baseline"]["cutoff"] == 0.24
    assert lock["selection_regions"] == ["Assam", "Bihar", "Kerala"]
    assert set(lock["models"]) == {"baseline", key}
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("B", "C"))
    key = parser.parse_args().key
    assert sklearn.__version__ == "1.8.0"
    path = RESULTS / key
    path.mkdir(exist_ok=True)
    samplers = (sample_file, EXTRA) if key == "C" else (sample_file,)
    india_comparison(reference=PRIOR, reference_key="add",
                     feature_sets={k: VARIANTS[k] for k in ("baseline", key)},
                     names=NAMES, samplers=samplers, results=path, replaced=())
    check_lock(key)
    print("Verified India holdouts, F1 sweep and locks for A and", key, flush=True)
