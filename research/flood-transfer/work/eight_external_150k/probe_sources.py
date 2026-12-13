"""Locate source flood maps, candidate catalog events, and satellite coverage."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import ee
import requests

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
COUNTRIES = {
    "england": (-2.60, 51.0, .10, 54.20),
    "shebelle": (44.85, 2.05, 45.75, 4.97),
    "yom": (99.55, 16.15, 100.40, 18.17),
    "busan": (128.74, 35.00, 129.32, 35.39),
    "sao_paulo": (-47.10, -24.03, -45.75, -23.29),
}
RADAR = {
    "oman": ((58.12, 22.53), "2024-04-13", "2024-04-22"),
    "busan": ((129.03, 35.19), "2020-07-22", "2020-08-09"),
    "sao_paulo": ((-46.64, -23.51), "2020-02-09", "2020-02-19"),
}
URLS = {
    "demak_unosat": "https://unosat.org/products/3810",
    "somalia_unosat": "https://unosat.org/products/3741",
    "italy_activation": "https://emergency.copernicus.eu/mapping/ems/activation/flood-emilia-romagna-italy-0",
    "italy_jrc": "https://data.jrc.ec.europa.eu/dataset/25303fdf-85b3-4658-9268-3ffbe00b2871",
    "england_features": "https://environment.data.gov.uk/spatialdata/recorded-flood-outlines/ogc/features/v1/collections?f=json",
    "england_wfs": "https://environment.data.gov.uk/spatialdata/recorded-flood-outlines/wfs?service=WFS&version=2.0.0&request=GetCapabilities",
}


def get_url(name, url):
    try:
        response = requests.get(url, timeout=30)
        print(name, response.status_code, len(response.content), response.url, flush=True)
        if response.ok:
            (SOURCE / (name + ".meta")).write_bytes(response.content)
    except requests.RequestException as error:
        print(name, str(error)[:250], flush=True)


def event_catalog(name, bounds):
    box = ee.Geometry.Rectangle(bounds)
    props = ["id", "dfo_country", "cc", "dfo_centroid_x", "dfo_centroid_y", "system:index", "system:time_start"]
    col = ee.ImageCollection("GLOBAL_FLOOD_DB/MODIS_EVENTS/V1").filterBounds(box)
    rows = col.toList(col.size()).map(lambda image: ee.Image(image).toDictionary(props)).getInfo()
    for row in rows:
        row["date"] = datetime.fromtimestamp(row["system:time_start"] / 1000, timezone.utc).date().isoformat()
    (SOURCE / f"{name}_catalog.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(name, len(rows), [(r["id"], r["date"], r["dfo_country"]) for r in rows], flush=True)


def radar_catalog(name, spec):
    xy, start, end = spec
    col = ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(ee.Geometry.Point(xy)).filterDate(start, end)
    props = ["system:index", "system:time_start", "relativeOrbitNumber_start", "orbitProperties_pass"]
    rows = col.toList(col.size()).map(lambda image: ee.Image(image).toDictionary(props)).getInfo()
    for row in rows:
        row["date"] = datetime.fromtimestamp(row["system:time_start"] / 1000, timezone.utc).isoformat()
    (SOURCE / f"{name}_radar.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(name, [(r["date"], r["relativeOrbitNumber_start"]) for r in rows], flush=True)


if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    with ThreadPoolExecutor(max_workers=10) as pool:
        network = [pool.submit(get_url, *request) for request in URLS.items()]
        catalog = [pool.submit(event_catalog, *event) for event in COUNTRIES.items()]
        radars = [pool.submit(radar_catalog, *event) for event in RADAR.items()]
        for task in network + catalog + radars:
            task.result()
