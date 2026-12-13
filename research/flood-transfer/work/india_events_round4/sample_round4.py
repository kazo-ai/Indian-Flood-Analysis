"""Sample the established 15 predictors for the additional Indian events."""
import os
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"
sys.path.insert(0, str(HERE.parent / "india_basin_expansion"))
from sample_features import sample_event_features

if __name__ == "__main__":
    selected = pd.read_csv(SAMPLES / "candidate_selection.csv")
    events = selected.loc[selected.selection.eq("selected"), "event"].tolist()
    sample_event_features(events, SAMPLES, project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
