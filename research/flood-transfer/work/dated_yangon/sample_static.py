"""Sample the frozen 17 static predictor definitions at the new Yangon cells."""
import os
from pathlib import Path
import sys

import ee
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLED = HERE / "sampled"
RIVERS = SAMPLED / "river_neighborhood"
sys.path.insert(0, str(WORK / "india_basin_expansion"))
sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_features import sample_event_features
from sample_rivers import build_layers, sample_place


if __name__ == "__main__":
    SAMPLED.mkdir(exist_ok=True)
    RIVERS.mkdir(exist_ok=True)
    roster = pd.read_csv(HERE / "data/yangon_locations.csv", index_col="rid", float_precision="round_trip")
    labels = SAMPLED / "yangon_labels.csv"
    roster.to_csv(labels)
    project = os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india")
    sample_event_features(["yangon"], SAMPLED, workers=7, project=project)
    ee.Initialize(project=project)
    layers, grid = build_layers()
    sample_place("yangon", layers, grid, grid.getInfo(), directory=RIVERS, locations=roster)
