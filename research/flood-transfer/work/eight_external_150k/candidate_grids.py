"""Retrieve classified pixels for documented event windows in the study regions."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import ee

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SOURCE = HERE / "source"
sys.path[:0] = [str(WORK / "india_events_round4"), str(WORK / "india_basin_expansion")]
from download_labels import GFD, INDIA_BORDER, label_grid
from sar_labels import labels

# The edge of the box is a sampling limit, while the country is checked in the source grid.
ARCHIVE_EVENTS = {
    "yom_2011": (3850, "Thailand", (99.62, 16.25, 100.27, 17.85)),
    "yom_2006": (2951, "Thailand", (99.62, 16.25, 100.27, 17.85)),
    "shebelle_2006": (2955, "Somalia", (45.08, 3.65, 45.52, 4.95)),
    "shebelle_2013": (4055, "Somalia", (45.08, 3.65, 45.52, 4.95)),
    "busan_2003": (2348, "Republic of Korea", (128.77, 35.01, 129.29, 35.38)),
    "busan_2002": (2045, "Republic of Korea", (128.77, 35.01, 129.29, 35.38)),
    "england_2007_hull": (3099, "United Kingdom", (-.71, 53.61, .02, 54.05)),
    "england_2007_severn": (3137, "United Kingdom", (-2.78, 51.68, -1.64, 52.8)),
    "england_2013_somerset": (4111, "United Kingdom", (-3.10, 50.92, -2.55, 51.35)),
}
RADAR_EVENTS = {
    "sao_paulo_2020": ("Brazil", ("São Paulo, February 2020", "2020-02-10", (-47.0, -23.72, -46.24, -23.36),
                                  (-46.64, -23.51)), ("2020-02-10", "2020-02-11")),
    "demak_2024": ("Indonesia", ("Demak, March 2024", "2024-03-19", (110.33, -7.13, 111.03, -6.66),
                                (110.64, -6.88)), ("2024-03-19", "2024-03-20")),
    "italy_2023": ("Italy", ("Emilia-Romagna, May 2023", "2023-05-23", (11.43, 44.19, 12.35, 44.72),
                             (11.97, 44.44)), ("2023-05-23", "2023-05-24")),
    "shebelle_2019": ("Somalia", ("Beledweyne, October 2019", "2019-10-30", (45.05, 4.50, 45.42, 4.95),
                                  (45.20, 4.74)), ("2019-10-27", "2019-11-03")),
    "oman_2024": ("Oman", ("Al Mudhaibi, April 2024", "2024-04-19", (57.85, 22.32, 58.45, 22.83),
                            (58.12, 22.53)), ("2024-04-19", "2024-04-20")),
}


def background(country):
    countries = ee.FeatureCollection(INDIA_BORDER).filter(ee.Filter.eq("ADM0_NAME", country))
    outline = ee.Image.constant(1).clip(countries.geometry()).rename("in_study_country")
    basins = ee.FeatureCollection("WWF/HydroSHEDS/v1/Basins/hybas_6")
    return (outline.addBands(basins.reduceToImage(["HYBAS_ID"], ee.Reducer.first()).rename("subbasin"))
            .addBands(basins.reduceToImage(["MAIN_BAS"], ee.Reducer.first()).rename("main_basin")))


def archive(event, spec):
    event_id, country, bounds = spec
    label_grid(event, bounds, background(country).rename(["in_india", "subbasin", "main_basin"]),
               event_id, directory=SOURCE)
    path = SOURCE / f"{event}.json"
    meta = json.loads(path.read_text())
    meta.update(boundary_band="in_india", boundary_meaning=f"inside {country}", site=event)
    for kind in ("start", "end"):
        t = meta[f"system:time_{kind}"] / 1000
        meta[f"date_{kind}"] = datetime.fromtimestamp(t, timezone.utc).date().isoformat()
    path.write_text(json.dumps(meta, indent=2) + "\n")


def radar(event, spec):
    country, settings, window = spec
    labels(event, settings, background(country), directory=SOURCE, window=window, boundary_band="in_study_country")


if __name__ == "__main__":
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    SOURCE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [(key, pool.submit(archive, key, spec)) for key, spec in ARCHIVE_EVENTS.items()]
        jobs.extend((key, pool.submit(radar, key, spec)) for key, spec in RADAR_EVENTS.items())
        for key, job in jobs:
            try:
                job.result()
            except Exception as error:
                print(f"{key}: {type(error).__name__}: {error}", flush=True)
