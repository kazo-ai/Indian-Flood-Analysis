"""Retrieve screened Indian event grids for the next training expansion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
sys.path.insert(0, str(HERE.parent / "india_basin_expansion"))
from download_labels import basin_background, label_grid

# Each anchor fixes the drainage before inspecting external performance.
REACHES = {
    "pennar_2007": (3107, "Pennar reach", (77.45, 14.26, 79.42, 15.55), (78.858, 14.587)),
    "barak_2018": (4632, "Barak Valley", (92.24, 24.36, 93.39, 25.54), (92.797, 24.832)),
    "indravati_2012": (3960, "Upper Indravati", (81.18, 18.48, 83.10, 19.97), (82.029, 19.106)),
    "upper_mahanadi_2012": (3966, "Upper Mahanadi", (81.16, 20.12, 83.29, 21.68), (82.070, 21.180)),
    "upper_mahanadi_2007": (3118, "Upper Mahanadi", (81.16, 20.12, 83.29, 21.68), (82.070, 21.180)),
    "sabarmati_2007": (3120, "Sabarmati reach", (71.62, 22.18, 73.29, 23.48), (72.565, 23.029)),
    "machchhu_2007": (3160, "Machchhu–Little Rann reach", (69.99, 21.97, 71.72, 23.34), (70.833, 22.813)),
    "ulhas_2006": (2935, "Ulhas–Vasai reach", (72.77, 18.90, 74.03, 20.10), (73.123, 19.257)),
    "sutlej_2007": (3164, "Upper Sutlej reach", (74.83, 30.55, 76.79, 31.58), (76.515, 31.001)),
    "subarnarekha_2005": (2754, "Subarnarekha reach", (86.63, 21.18, 87.95, 22.36), (87.205, 21.825)),
    "yamuna_2010": (3717, "Upper Yamuna reach", (76.65, 27.96, 77.95, 29.37), (77.249, 28.674)),
}

if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    geography = basin_background()
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(label_grid, event, bounds, geography, dfo, directory=SOURCE)
                for event, (dfo, _, bounds, _) in REACHES.items()]
        for task in jobs:
            task.result()
