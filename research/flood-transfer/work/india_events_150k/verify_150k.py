"""Audit the event labels, cutoffs, model files, and external score tables."""
import json

import numpy as np
import pandas as pd

from sample_events import SOURCE, TRAINING_ROSTERS
from prepare_points import gfd_masks
from run_150k import BASELINE, BASELINE_ROWS, EVENT_PLAN, HERE, RESULTS, TARGET_ROWS, WORK
from verify_round4 import nearest_km, sha256, verify_scores


def verify_events():
    earlier = pd.concat([pd.read_csv(p, usecols=["lat", "lon"]) for p in TRAINING_ROSTERS], ignore_index=True)
    new = pd.read_csv(RESULTS / "new_india_training_roster.csv")
    plan = pd.read_csv(EVENT_PLAN).set_index("event")
    sites = plan[plan.retained_rows.gt(0)].sort_index()
    assert len(earlier) == BASELINE_ROWS and len(new) == TARGET_ROWS - BASELINE_ROWS
    assert not new.duplicated(["lat", "lon"]).any()
    counts = new.groupby(["event", "flooded"]).size().unstack()
    assert (counts[0] == counts[1]).all() and counts.sum(axis=1).equals(sites.retained_rows)
    sylhet = pd.read_csv(WORK / "new_country/data/test_locations.csv", usecols=["lat", "lon"])
    distances = []
    for event, rows in new.groupby("event"):
        previous_km = nearest_km(earlier, rows)
        assert previous_km >= 50
        with np.load(SOURCE / f"{event}.npz") as source:
            ix = (rows.source_row.to_numpy(), rows.source_col.to_numpy())
            geography = (source["in_india"] == 1) & (source["main_basin"] > 0)
            assert geography[ix].all()
            if sites.loc[event, "label_source"] == "archive":
                flood, dry = gfd_masks(source, geography)
            else:
                valid = geography & (source["valid_fraction"] >= .80)
                flood = valid & (source["new_water_fraction"] >= .50)
                dry = valid & (source["dry_fraction"] >= .80)
            assert flood[ix][rows.flooded.eq(1)].all() and dry[ix][rows.flooded.eq(0)].all()
        distances.append(dict(event=event, retained_rows=len(rows), nearest_prior_india_km=previous_km,
                              nearest_sylhet_test_km=nearest_km(sylhet, rows)))
    pd.DataFrame(distances).to_csv(RESULTS / "event_distance_audit.csv", index=False)
    print(pd.DataFrame(distances).to_string(index=False))


if __name__ == "__main__":
    lock = json.loads((RESULTS / "india_model_lock.json").read_text())
    assert lock["models"]["baseline"]["rows"] == BASELINE_ROWS and lock["models"]["more"]["rows"] == TARGET_ROWS
    assert len(lock["features"]) == 16
    for model in lock["models"].values():
        assert sha256(WORK / model["model_path"]) == model["model_sha256"]
    for file, checksum in lock["input_sha256"].items():
        assert sha256(WORK / file) == checksum
    verify_events()
    verify_scores(lock, RESULTS, BASELINE)
    print("Verified the 150,000-row roster, two India-only cutoffs, model digests, and all external score rows.")
