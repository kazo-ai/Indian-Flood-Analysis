"""Retrieve radar flood footprints for documented Indian reaches."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
sys.path.insert(0, str(HERE.parent / "india_events_round4"))
from sar_labels import basin_background, labels

# Lower-gradient river reaches are listed first. Dates refer to documented floods.
EVENTS = {
    "rapti_2022": ("Rapti–Balrampur", "2022-10-10", (81.72, 27.15, 82.78, 27.83), (82.233, 27.425)),
    "upper_brahmaputra_2024": ("Upper Brahmaputra–Majuli", "2024-07-04", (93.72, 26.68, 94.77, 27.41), (94.167, 27.004)),
    "subarnarekha_2024": ("Subarnarekha–Balasore", "2024-09-19", (86.92, 21.49, 87.57, 22.18), (87.218, 21.804)),
    "panchganga_2021": ("Panchganga–Kolhapur", "2021-07-24", (74.02, 16.45, 74.84, 17.02), (74.347, 16.721)),
    "beas_2023": ("Lower Beas–Kapurthala", "2023-07-12", (74.86, 31.04, 75.45, 31.75), (75.137, 31.284)),
    "budameru_2024": ("Budameru–Vijayawada", "2024-09-03", (80.38, 16.28, 81.06, 16.79), (80.623, 16.527)),
    "middle_mahanadi_2022": ("Middle Mahanadi–Sonepur", "2022-08-17", (83.53, 20.50, 84.65, 21.19), (83.920, 20.829)),
    "kaleshwaram_2022": ("Middle Godavari–Kaleshwaram", "2022-07-16", (79.56, 18.46, 80.50, 19.22), (80.046, 18.821)),
    "ganga_bhagalpur_2024": ("Ganga–Bhagalpur", "2024-09-22", (86.54, 24.93, 87.82, 25.52), (87.003, 25.265)),
    "chambal_2022": ("Chambal–Kota", "2022-08-23", (75.57, 24.82, 76.42, 25.55), (75.886, 25.211)),
}


if __name__ == "__main__":
    sources = sys.argv[1:] or list(EVENTS)
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    background = basin_background()
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {name: pool.submit(labels, name, EVENTS[name], background, directory=SOURCE) for name in sources}
        for event, job in jobs.items():
            try:
                job.result()
            except ee.EEException as error:
                print(f"{event}: raster unavailable ({error})", flush=True)
