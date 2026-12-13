"""Read the public satellite catalogs for three documented urban floods."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os

import ee

HERE = Path(__file__).resolve().parent
PROJECT = os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india")
EVENTS = {
    "hyderabad_2020_urban": ("Hyderabad", (78.29, 17.23, 78.62, 17.57), "2020-10-13", "2020-10-20"),
    "chennai_2023_urban": ("Chennai", (80.10, 12.93, 80.32, 13.19), "2023-12-04", "2023-12-10"),
    "vadodara_2024_urban": ("Vadodara", (73.09, 22.21, 73.27, 22.40), "2024-08-26", "2024-09-01"),
}
SATELLITES = {
    "radar": ("COPERNICUS/S1_GRD", ["relativeOrbitNumber_start", "orbitProperties_pass",
                                   "transmitterReceiverPolarisation", "instrumentMode"]),
    "optical": ("COPERNICUS/S2_SR_HARMONIZED", ["CLOUDY_PIXEL_PERCENTAGE"]),
    "landsat": ("LANDSAT/LC08/C02/T1_L2", ["CLOUD_COVER"]),
}


def scene_search(event, spec, kind, catalog):
    _, bounds, start, end = spec
    asset, attributes = catalog
    collection = ee.ImageCollection(asset).filterBounds(ee.Geometry.Rectangle(bounds)).filterDate(start, end)
    attrs = ["system:index", "system:time_start", *attributes]
    entries = collection.map(lambda img: ee.Feature(None, img.toDictionary(attrs))).getInfo()["features"]
    records = [e["properties"] for e in entries]
    print(event, kind, records, flush=True)
    return event, kind, records


if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(scene_search, event, spec, kind, catalog)
                 for event, spec in EVENTS.items() for kind, catalog in SATELLITES.items()]
        data = [task.result() for task in tasks]
    (HERE / "source/available_scenes.json").write_text(json.dumps(data, indent=2) + "\n")
    image = ee.Image(ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").first())
    print("FABDEM reference grid", image.getInfo()["bands"], flush=True)
