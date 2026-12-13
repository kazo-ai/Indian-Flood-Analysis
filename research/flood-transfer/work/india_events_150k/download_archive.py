"""Retrieve reserved archive flood reaches from the Global Flood Database."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
sys.path.insert(0, str(HERE.parent / "india_basin_expansion"))
from download_labels import basin_background, label_grid

# Unique Dartmouth Flood Observatory events absent from the 100k model.
REACHES = {
    "murshidabad_2000": (1641, "Bhagirathi–Murshidabad", (87.85, 23.70, 88.68, 24.60), (88.245, 24.169)),
    "gorakhpur_2001": (1789, "Lower Rapti–Gorakhpur", (82.80, 26.44, 83.81, 27.13), (83.350, 26.713)),
    "vellaru_2005": (2758, "Vellar–Vriddhachalam", (78.98, 11.36, 79.76, 12.02), (79.326, 11.519)),
    "ganges_varanasi_2006": (2894, "Ganga–Varanasi", (82.80, 25.11, 83.54, 25.93), (83.134, 25.413)),
    "purna_2007": (3119, "Purna–Amravati", (76.89, 20.74, 78.02, 21.47), (77.611, 21.106)),
    "hugli_east_2007": (3122, "Lower Ganges east of Kolkata", (88.24, 22.25, 89.09, 23.15), (88.654, 22.656)),
    "lohit_2007": (3128, "Lohit–Sadiya", (95.00, 27.30, 96.05, 27.97), (95.546, 27.805)),
    "gundlakamma_2007": (3191, "Gundlakamma–Prakasam", (79.39, 15.33, 80.23, 16.09), (79.985, 15.640)),
    "upper_brahmani_2008": (3382, "Upper Brahmani–Rengali", (84.12, 21.28, 85.15, 22.20), (84.972, 21.438)),
    "ayodhya_2015": (4282, "Ghaghara–Ayodhya", (81.77, 26.34, 82.70, 27.01), (82.269, 26.745)),
    "amarkantak_2016": (4378, "Upper Narmada–Dindori", (80.44, 22.20, 81.22, 23.13), (81.002, 22.879)),
    "ramganga_2017": (4507, "Ramganga–Moradabad", (78.30, 28.30, 79.38, 29.32), (78.820, 28.838)),
    "jhelum_2018": (4640, "Jhelum–Srinagar", (74.30, 33.72, 75.35, 34.36), (74.881, 33.985)),
    "prayagraj_2018": (4673, "Ganga–Prayagraj", (81.55, 25.10, 82.71, 25.95), (81.935, 25.388)),
}


if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    background = basin_background()
    with ThreadPoolExecutor(max_workers=7) as pool:
        tasks = {pool.submit(label_grid, key, bounds, background, dfo, directory=SOURCE): key
                 for key, (dfo, _, bounds, _) in REACHES.items()}
        for job in as_completed(tasks):
            try:
                job.result()
            except ee.EEException as error:
                print(f"{tasks[job]}: raster unavailable ({error})", flush=True)
