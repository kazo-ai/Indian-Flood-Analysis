"""Select independent event-labeled cells beyond both previous rounds."""
from pathlib import Path
import sys

import pandas as pd

from download_round3 import REACHES, SOURCE

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLES = HERE / "samples"
ROUND1 = WORK / "india_basin_expansion/results"
ROUND2 = WORK / "more_india_events/results"
sys.path.insert(0, str(ROUND2.parent))
from prepare import prepare_reaches

PRIOR_ROSTERS = [WORK / "repo/data/processed/flood_dataset.csv", ROUND1 / "new_basin_training_roster.csv",
                 ROUND2 / "new_india_training_roster.csv"]
PRIOR_BASINS = [ROUND1 / "new_basin_samples.csv", ROUND2 / "new_india_basins.csv"]

if __name__ == "__main__":
    known = pd.concat([pd.read_csv(p).hydrobasins_main_basin for p in PRIOR_BASINS], ignore_index=True)
    prepare_reaches(REACHES, SOURCE, SAMPLES, PRIOR_ROSTERS, known)
