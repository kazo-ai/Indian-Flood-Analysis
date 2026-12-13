"""Retrieve candidate Indian satellite label grids for the third data round."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
PREVIOUS = HERE.parent / "india_basin_expansion"
sys.path.insert(0, str(PREVIOUS))
from download_labels import basin_background, label_grid

REACHES = {
    "ghaggar_2010": (3674, "Ghaggar floodplain", (74.70, 29.40, 76.72, 30.79), (76.103, 29.825)),
    "damodar_2017": (4499, "Damodar–Hooghly reach", (86.55, 22.30, 88.55, 23.62), (87.316, 23.465)),
    "cauvery_2012": (4001, "Cauvery drainage", (78.15, 10.35, 79.91, 11.40), (79.130, 10.881)),
    "cauvery_2005": (2758, "Cauvery drainage", (78.15, 10.35, 79.91, 11.40), (79.130, 10.881)),
    "manipur_2007": (3208, "Manipur River valley", (93.65, 23.98, 94.31, 24.98), (93.88, 24.58)),
    "west_tripura_2018": (4632, "West Tripura drainages", (91.10, 23.02, 91.91, 24.09), (91.401, 23.844)),
    "sharda_2014": (4171, "Sharda–upper Ghaghara", (79.62, 26.61, 81.44, 28.12), (80.805, 27.968)),
}

if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    base = basin_background()
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(label_grid, key, bounds, base, dfo, directory=SOURCE)
                 for key, (dfo, _, bounds, _) in REACHES.items()]
        for task in tasks:
            task.result()
