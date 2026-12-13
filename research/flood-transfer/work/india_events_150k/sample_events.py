"""Label the reserve Indian archive and radar events and extract matching predictors."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from download_radar import EVENTS, SOURCE
from download_archive import REACHES

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = HERE / "samples"
ROUND4 = WORK / "india_events_round4"
sys.path.insert(0, str(ROUND4))
sys.path.insert(0, str(WORK / "india_basin_expansion"))
sys.path.insert(0, str(WORK / "more_india_events"))
from prepare import prepare_reaches
from prepare_sar import prepare_event
from prepare_round4 import PRIOR_ROSTERS
from sample_features import sample_event_features

TRAINING_ROSTERS = [*PRIOR_ROSTERS, ROUND4 / "results/new_india_training_roster.csv",
                    WORK / "india_events_100k/results/new_india_training_roster.csv"]
PRE_SAMPLE_PER_CLASS = 3400
RADAR_ANCHORS = {"ravi_2025": (75.242, 32.071)}
REJECTED_SCENES = {"tamiraparani_2023": "radar acquisition predates documented flooding"}
RESERVE_EVENTS = ("ramnagar_2021", "bastar_2025", "supaul_2024", "mathura_2023")


def valid_anchor(event, anchor):
    receipt = json.loads((SOURCE / f"{event}.json").read_text())
    dx, _, x0, _, dy, y0 = receipt["transform"]
    lon, lat = anchor
    row, col = int(np.floor((lat-y0)/dy)), int(np.floor((lon-x0)/dx))
    with np.load(SOURCE / f"{event}.npz") as data:
        return data["in_india"][row, col] == 1 and data["main_basin"][row, col] > 0


def make_radar_labels(events):
    locations = pd.concat([pd.read_csv(p, usecols=["lat", "lon"]) for p in TRAINING_ROSTERS], ignore_index=True)
    assert len(locations) == 100_000
    prior = BallTree(np.deg2rad(locations[["lat", "lon"]].to_numpy()), metric="haversine")
    earlier_reaches = pd.DataFrame({"region": [], "selection": []})
    rows = []
    for event in events:
        anchor = RADAR_ANCHORS.get(event, EVENTS[event][3])
        reason = REJECTED_SCENES.get(event)
        if not reason and (SOURCE / f"{event}.json").exists() and not valid_anchor(event, anchor):
            reason = "reach anchor outside the shared India land mask"
        if reason:
            report = dict(event=event, region=EVENTS[event][0], selection=reason)
        else:
            report = prepare_event(event, earlier_reaches, prior, events=EVENTS, source=SOURCE, samples=SAMPLES,
                                   sample_cap=PRE_SAMPLE_PER_CLASS, anchor=RADAR_ANCHORS.get(event))
        rows.append(report)
        print(report, flush=True)
    return pd.DataFrame(rows)


def make_archive_labels(events):
    ready = {name: REACHES[name] for name in events if (SOURCE / f"{name}.json").exists()
             and valid_anchor(name, REACHES[name][3])}
    prepare_reaches(ready, SOURCE, SAMPLES, TRAINING_ROSTERS, [], tributary_candidates=tuple(ready),
                    sample_cap=PRE_SAMPLE_PER_CLASS, selection_filename="archive_candidates.csv")


def sample_predictors(dataset, only=None):
    selected = pd.read_csv(SAMPLES / f"{dataset}_candidates.csv")
    events = selected.loc[selected.selection.eq("selected"), "event"]
    if only:
        events = events[events.isin(only)]
    sample_event_features(events.tolist(), SAMPLES, workers=8,
                          project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["labels", "predictors"])
    parser.add_argument("dataset", choices=["archive", "radar", "radar_reserve"])
    parser.add_argument("events", nargs="*")
    args = parser.parse_args()
    SAMPLES.mkdir(exist_ok=True)
    if args.stage == "predictors":
        sample_predictors(args.dataset, args.events)
    elif args.dataset == "archive":
        make_archive_labels(args.events or REACHES)
    else:
        default_events = (RESERVE_EVENTS if args.dataset == "radar_reserve"
                          else [event for event in EVENTS if event not in RESERVE_EVENTS])
        candidates = make_radar_labels(args.events or default_events)
        candidates.to_csv(SAMPLES / f"{args.dataset}_candidates.csv", index=False)
