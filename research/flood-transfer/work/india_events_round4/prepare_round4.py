"""Prepare the additional India-only label samples."""
from pathlib import Path
import sys

import pandas as pd

from download_round4 import REACHES, SOURCE

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = HERE / "samples"
sys.path.insert(0, str(WORK / "more_india_events"))
from prepare import prepare_reaches

PRIOR_ROSTERS = [
    WORK / "repo/data/processed/flood_dataset.csv",
    WORK / "india_basin_expansion/results/new_basin_training_roster.csv",
    WORK / "more_india_events/results/new_india_training_roster.csv",
    WORK / "india_events_round3/results/new_india_training_roster.csv",
]
PRIOR_BASINS = [
    WORK / "india_basin_expansion/results/new_basin_samples.csv",
    WORK / "more_india_events/results/new_india_basins.csv",
    WORK / "india_events_round3/results/new_india_basins.csv",
]
TRIBUTARIES = ("indravati_2012", "upper_mahanadi_2012", "upper_mahanadi_2007", "yamuna_2010", "barak_2018")

if __name__ == "__main__":
    known = pd.concat([pd.read_csv(p).hydrobasins_main_basin for p in PRIOR_BASINS], ignore_index=True)
    prepare_reaches(REACHES, SOURCE, SAMPLES, PRIOR_ROSTERS, known, tributary_candidates=TRIBUTARIES)
