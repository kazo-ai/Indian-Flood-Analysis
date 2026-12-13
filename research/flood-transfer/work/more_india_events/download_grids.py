"""Retrieve satellite label grids for historically documented candidate reaches."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
PREVIOUS = HERE.parent / "india_basin_expansion"
sys.path.insert(0, str(PREVIOUS))
from download_labels import basin_background, label_grid

# Fixed study windows and a point on each named drainage reach, in WGS84.
REACHES = {
    "krishna_2009": (3551, "Krishna–Tungabhadra", (77.40, 15.40, 79.45, 16.85), (78.047, 15.843)),
    "godavari_2006": (2940, "Godavari", (80.02, 16.80, 82.10, 18.26), (80.893, 17.671)),
    "tapi_2006": (2935, "Tapi", (72.62, 20.97, 74.20, 21.80), (72.838, 21.210)),
    "narmada_2016": (4378, "Narmada", (77.15, 22.23, 79.36, 23.55), (77.731, 22.758)),
    "narmada_2005": (2734, "Narmada", (72.55, 21.43, 74.55, 22.47), (73.023, 21.702)),
    "brahmani_2007": (3195, "Brahmani–Baitarani drainage", (85.23, 20.85, 86.97, 22.08), (86.047, 20.940)),
    "cauvery_2015": (4251, "Cauvery", (77.98, 10.44, 79.91, 11.28), (79.138, 10.881)),
    "mahi_2011": (3864, "Mahi", (72.71, 21.97, 74.37, 23.18), (73.072, 22.425)),
}

if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    background = basin_background()
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(label_grid, name, bounds, background, event, directory=SOURCE)
                 for name, (event, _, bounds, _) in REACHES.items()]
        for task in tasks:
            task.result()
