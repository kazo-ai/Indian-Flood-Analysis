"""Retrieve public Sentinel-1 labels for documented Indian event windows."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
sys.path.insert(0, str(HERE.parent / "india_events_round4"))
from sar_labels import basin_background, labels

# Dates and fixed reach bounds are based on published flood accounts.
EVENTS = {
    "ravi_2025": ("Ravi–Gurdaspur", "2025-09-04", (74.75, 31.85, 75.40, 32.36), (75.155, 32.120), ("2025-08-28", "2025-09-06")),
    "jhelum_2025": ("Jhelum–Pampore", "2025-09-04", (74.61, 33.73, 75.22, 34.20), (74.920, 33.965), ("2025-09-03", "2025-09-08")),
    "pennaiyar_2024": ("Pennaiyar–Villupuram", "2024-12-02", (78.92, 11.66, 79.83, 12.43), (79.445, 11.885), ("2024-12-01", "2024-12-06")),
    "tamiraparani_2023": ("Tamiraparani–Tirunelveli", "2023-12-18", (77.32, 8.49, 78.08, 9.06), (77.696, 8.743), ("2023-12-17", "2023-12-23")),
    "pennar_2025": ("Pennar–Nellore", "2025-11-02", (79.22, 14.09, 80.19, 14.79), (79.922, 14.496), ("2025-10-29", "2025-11-06")),
    "laksar_2023": ("Solani–Laksar", "2023-07-13", (77.75, 29.53, 78.32, 30.00), (78.043, 29.743), ("2023-07-11", "2023-07-18")),
    "buxar_2025": ("Ganga–Buxar", "2025-08-05", (83.62, 25.34, 84.43, 25.96), (83.995, 25.555), ("2025-08-02", "2025-08-09")),
    "chambal_2019": ("Chambal–Kota", "2019-09-16", (75.57, 24.82, 76.42, 25.55), (75.886, 25.211), ("2019-09-13", "2019-09-20")),
    "ghataprabha_2019": ("Ghataprabha–Mudhol", "2019-10-23", (74.91, 15.92, 75.71, 16.48), (75.284, 16.320), ("2019-10-21", "2019-10-27")),
    "bhima_2020": ("Bhima–Kalaburagi", "2020-10-18", (76.08, 16.65, 77.00, 17.29), (76.480, 17.094), ("2020-10-16", "2020-10-21")),
    "teesta_2025": ("Teesta–Jalpaiguri", "2025-10-05", (88.44, 26.41, 89.07, 26.98), (88.732, 26.573), ("2025-10-05", "2025-10-10")),
    "tinsukia_2020": ("Lohit–Tinsukia", "2020-07-12", (95.00, 27.37, 96.00, 28.00), (95.470, 27.672), ("2020-07-10", "2020-07-17")),
    "vamsadhara_2018": ("Vamsadhara–Srikakulam", "2018-10-13", (83.72, 18.20, 84.39, 18.81), (83.984, 18.422), ("2018-10-11", "2018-10-17")),
    "kutch_2024": ("Kutch–Bhuj", "2024-08-29", (69.04, 22.80, 69.96, 23.63), (69.614, 23.278), ("2024-08-27", "2024-09-03")),
    "luni_2017": ("Lower Luni–Jalore", "2017-07-26", (71.45, 24.61, 72.42, 25.47), (71.791, 24.983), ("2017-07-24", "2017-08-01")),
    "musi_2020": ("Musi–Hyderabad", "2020-10-17", (78.15, 17.08, 79.01, 17.75), (78.694, 17.359), ("2020-10-13", "2020-10-20")),
    "chaliyar_2019": ("Chaliyar–Nilambur", "2019-08-10", (75.84, 10.99, 76.53, 11.55), (76.207, 11.278), ("2019-08-08", "2019-08-14")),
    "narmada_upper_2023": ("Narmada–Mandleshwar", "2023-09-17", (75.13, 21.81, 76.03, 22.55), (75.668, 22.167), ("2023-09-15", "2023-09-21")),
    "sindh_2021": ("Sindh–Datia", "2021-08-05", (77.99, 25.49, 78.70, 26.12), (78.462, 25.833), ("2021-08-03", "2021-08-10")),
    "mathura_2023": ("Yamuna–Mathura", "2023-07-23", (77.35, 26.98, 78.23, 27.62), (77.704, 27.468), ("2023-07-17", "2023-07-27")),
    "ramnagar_2021": ("Kosi–Ramnagar", "2021-10-19", (78.79, 28.90, 79.38, 29.49), (79.131, 29.337), ("2021-10-18", "2021-10-25")),
    "bastar_2025": ("Indravati–Bastar", "2025-08-29", (81.65, 18.81, 82.36, 19.49), (82.013, 19.100), ("2025-08-27", "2025-09-04")),
    "mahi_2023": ("Mahi–Banswara", "2023-09-17", (73.97, 23.25, 74.68, 23.95), (74.263, 23.552), ("2023-09-16", "2023-09-22")),
    "supaul_2024": ("Kosi–Supaul", "2024-09-30", (86.50, 26.31, 87.19, 26.94), (86.735, 26.650), ("2024-09-29", "2024-10-06")),
    "savitri_2019": ("Savitri–Mahad", "2019-08-06", (73.19, 17.77, 73.66, 18.30), (73.412, 18.081), ("2019-08-05", "2019-08-11")),
    "rushikulya_2018": ("Rushikulya–Ganjam", "2018-10-12", (84.54, 19.10, 85.18, 19.76), (84.891, 19.492), ("2018-10-11", "2018-10-17")),
}


def get_event(name, background):
    *spec, window = EVENTS[name]
    labels(name, spec, background, directory=SOURCE, window=window)


if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    background = basin_background()
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {pool.submit(get_event, name, background): name for name in (sys.argv[1:] or EVENTS)}
        for job in as_completed(tasks):
            try:
                job.result()
            except ee.EEException as error:
                print(f"{tasks[job]}: raster unavailable ({error})", flush=True)
