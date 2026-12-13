"""Sample the established predictor layers on the selected India flood cells."""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"
sys.path.insert(0, str(HERE.parent / "india_basin_expansion"))
from sample_features import sample_event_features

if __name__ == "__main__":
    selection = pd.read_csv(SAMPLES / "candidate_selection.csv")
    events = selection.loc[selection.selection.eq("selected"), "event"].tolist()
    sample_event_features(events, SAMPLES)
