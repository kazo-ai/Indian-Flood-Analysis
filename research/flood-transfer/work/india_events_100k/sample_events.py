"""Prepare Indian radar labels and sample the unchanged predictor layers."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from download_events import EVENTS, SOURCE

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = HERE / "samples"
ROUND4 = WORK / "india_events_round4"
sys.path.insert(0, str(ROUND4))
sys.path.insert(0, str(WORK / "india_basin_expansion"))
from prepare_sar import prepare_event
from prepare_round4 import PRIOR_ROSTERS
from sample_features import sample_event_features


def make_labels():
    roster_paths = [*PRIOR_ROSTERS, ROUND4 / "results/new_india_training_roster.csv"]
    locations = pd.concat([pd.read_csv(p, usecols=["lat", "lon"]) for p in roster_paths], ignore_index=True)
    assert len(locations) == 81_922
    prior = BallTree(np.deg2rad(locations[["lat", "lon"]].to_numpy()), metric="haversine")
    earlier_reaches = pd.DataFrame({"region": [], "selection": []})
    receipts = []
    for event in EVENTS:
        receipt = SOURCE / f"{event}.json"
        if (event == "chambal_2022" and receipt.exists()
                and json.loads(receipt.read_text())["radar_day"] < "2022-08-21"):
            result = dict(event=event, region=EVENTS[event][0], selection="radar scene before documented flood")
        else:
            result = prepare_event(event, earlier_reaches, prior, events=EVENTS, source=SOURCE, samples=SAMPLES)
        receipts.append(result)
        print(result, flush=True)
    pd.DataFrame(receipts).to_csv(SAMPLES / "candidate_selection.csv", index=False)


def sample_predictors():
    selected = pd.read_csv(SAMPLES / "candidate_selection.csv")
    events = selected.loc[selected.selection.eq("selected"), "event"].tolist()
    sample_event_features(events, SAMPLES, project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["labels", "predictors"])
    SAMPLES.mkdir(exist_ok=True)
    {"labels": make_labels, "predictors": sample_predictors}[parser.parse_args().stage]()
