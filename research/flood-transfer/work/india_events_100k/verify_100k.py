"""Verify retained samples, the model locks, and the four external comparisons."""
import json

import numpy as np
import pandas as pd

from run_100k import BASELINE, BASELINE_ROWS, EVENT_PLAN, HERE, RESULTS, TARGET_ROWS, WORK
from verify_round4 import EARLIER_ROSTERS, nearest_km, sha256, verify_scores


def verify_events():
    roster_sources = [*(WORK / path for path in EARLIER_ROSTERS), BASELINE / "new_india_training_roster.csv"]
    original = pd.concat([pd.read_csv(path, usecols=["lat", "lon"]) for path in roster_sources], ignore_index=True)
    assert len(original) == BASELINE_ROWS
    new = pd.read_csv(RESULTS / "new_india_training_roster.csv")
    assert len(new) == TARGET_ROWS - BASELINE_ROWS and not new.duplicated(["lon", "lat"]).any()
    plan = pd.read_csv(EVENT_PLAN).set_index("event").retained_rows
    planned = plan[plan.gt(0)].sort_index()
    counts = new.groupby(["event", "flooded"]).size().unstack()
    assert (counts[0] == counts[1]).all() and counts.sum(axis=1).equals(planned)
    assert 6 <= len(counts) <= 8
    rows = []
    sylhet = pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=["lat", "lon"])
    for event, points in new.groupby("event"):
        nearest_prior = nearest_km(original, points)
        assert nearest_prior >= 50
        with np.load(HERE / "source" / f"{event}.npz") as grid:
            ix = (points.source_row.to_numpy(), points.source_col.to_numpy())
            assert (grid["in_india"][ix] == 1).all() and (grid["valid_fraction"][ix] >= .8).all()
            assert np.array_equal(grid["new_water_fraction"][ix] >= .5, points.flooded.eq(1))
            assert (grid["dry_fraction"][ix][points.flooded.eq(0)] >= .8).all()
        rows.append(dict(event=event, retained_rows=len(points), nearest_prior_india_km=nearest_prior,
                         nearest_sylhet_test_km=nearest_km(sylhet, points)))
    pd.DataFrame(rows).to_csv(RESULTS / "event_distance_audit.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    lock = json.loads((RESULTS / "india_model_lock.json").read_text())
    assert lock["models"]["baseline"]["rows"] == BASELINE_ROWS
    assert lock["models"]["more"]["rows"] == TARGET_ROWS
    for model in lock["models"].values():
        assert sha256(WORK / model["model_path"]) == model["model_sha256"]
    for path, checksum in lock["input_sha256"].items():
        assert sha256(WORK / path) == checksum
    verify_events()
    verify_scores(lock, RESULTS, BASELINE)
    print("Verified the event roster, two India-only cutoffs, both model checksums, and all external score rows.")
