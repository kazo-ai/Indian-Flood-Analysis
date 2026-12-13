"""Checked inputs for the A ponding experiment."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REFERENCE = WORK / "india_def_150k/results"
FOLDS = REFERENCE / "india_cutoffs"
RECEIPT = FOLDS / "india_cutoff_lock.json"
FOLD_SCORES = FOLDS / "india_fold_predictions.csv.gz"
SITES = ("laos", "yeoju", "england", "sao_paulo")
URBAN = ("Chennai", "Vijayawada")
CUTOFF = .24
FAR_M = 1000
MIN_SCORES = (.08, .12, .16, .20, .22, .24)
LOWER_MIN_SCORES = (0.0, .02, .04, .06, .08, .12, .16, .18, .20)
MIN_FRACTIONS = (.02, .05, .10, .15, .20, .30, .40, .50)
FRACTION = "ponding_fraction_100m"
RADIUS_M = 100
MIN_DEPTH_M = .5
MIN_COVERAGE = .90

sys.path.insert(0, str(REFERENCE.parent))
from run_def import OUT as REFERENCE_SCORES, digest, load_test, locations, metrics
from no_annual_rain import verify_metrics
from run_trial import load_150k
import numpy as np
import pandas as pd

RULE = HERE / "india_ponding_lock.json"
LOWER_RUN = HERE / "lower_floor"


def india():
    lock = json.loads(RECEIPT.read_text())
    assert lock["model"]["training_rows"] == 150_000 and lock["model"]["cutoff"] == CUTOFF
    assert digest(WORK / lock["model"]["model_path"]) == lock["model"]["model_sha256"]
    prior_path = REFERENCE / "india_model_lock.json"
    original = json.loads(prior_path.read_text())
    for key in ("columns", "training_rows", "cutoff", "model_path", "model_sha256"):
        assert lock["model"][key] == original["models"]["baseline"][key]
    checks = {WORK / name: sha for name, sha in lock["files"].items()}
    assert all(digest(path) == sha for path, sha in checks.items()) and FOLD_SCORES in checks
    x, roster, sources, _, _ = load_150k(write_roster=False)
    assert x.index.equals(roster.index) and len(roster) == 150_000
    for path in sources:
        assert digest(path) == original["inputs"][path.relative_to(WORK).as_posix()]
    points = pd.read_csv(FOLD_SCORES, float_precision="round_trip").set_index("rid")
    assert points.index.is_unique
    reference_folds = pd.read_csv(FOLDS / "fold_audit.csv")
    assert points.region.unique().tolist() == reference_folds.region.tolist()
    np.testing.assert_array_equal(points.groupby("region", sort=False).size(), reference_folds.test_rows)
    np.testing.assert_array_equal(points.flood, roster.flooded.loc[points.index])
    points["distance_to_river"] = x.loc[points.index, "distance_to_river"]
    assert points.score.between(0, 1).all() and points.distance_to_river.notna().all()
    evidence = {path: digest(path) for path in [RECEIPT, prior_path, FOLD_SCORES, FOLDS / "fold_audit.csv"]}
    return points, roster[["lon", "lat"]], evidence


def external(site):
    features, points = load_test(site)
    coords = locations(site)
    archive = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", index_col="rid", float_precision="round_trip",
                          usecols=["rid", "flood", "A_score", "A_call"])
    assert archive.index.equals(features.index) and archive.index.equals(coords.index)
    np.testing.assert_array_equal(points.flood, archive.flood)
    np.testing.assert_allclose(points.prior_score, archive.A_score, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(archive.A_call, archive.A_score > CUTOFF)
    archive = archive.rename(columns={"A_score": "score"})
    archive["distance_to_river"] = features.distance_to_river
    assert archive.distance_to_river.notna().all()
    return archive, coords


def eligible(points, minimum):
    return points.distance_to_river.gt(FAR_M) & points.score.le(CUTOFF) & points.score.ge(minimum)


def paths(site, run=HERE):
    out = run / "sampled" / f"{site}.csv"
    return out, out.with_suffix(".json")


def write_csv(frame, path, *, index=False):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=index, compression="gzip" if path.suffix == ".gz" else None)
    temp.replace(path)


def write_json(value, path):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)
