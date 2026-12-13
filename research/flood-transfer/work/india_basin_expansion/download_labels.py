"""Download event label grids and HydroBASINS masks for new Indian regions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
import urllib.request

import ee
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "source"
GFD = "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"
HYDRO = "WWF/HydroSHEDS/v1/Basins/hybas_5"
INDIA_BORDER = "FAO/GAUL/2015/level0"
SECTORS = {
    "saurashtra_2015": (4265, (70.65, 20.85, 72.21, 22.22)),
    "chennai_2015": (4309, (79.58, 12.55, 80.36, 13.5)),
}
ODISHA_BOX = (85.55, 19.87, 86.93, 20.83)
ZENODO = {
    "OD_pre_binary.tif": "ef0327867ceebe24b709a5b22cc61abb",
    "OD_post_binary.tif": "cf2879e8a55f30ae33cafb2cb39b8cab",
    "OD_inundation.tif": "15470a51f722c78e20aaf6cb25ee93d9",
}


def download_zenodo(name, value):
    dest = DATA / name
    if not dest.exists():
        url = f"https://zenodo.org/records/4390084/files/{name}?download=1"
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read()
        assert md5(payload).hexdigest() == value, f"Published checksum mismatch: {name}"
        dest.write_bytes(payload)
    assert md5(dest.read_bytes()).hexdigest() == value
    print(f"Verified {name}, {dest.stat().st_size:,} bytes.", flush=True)


def grid_for(bounds, transform):
    dx, _, x0, _, dy, y0 = transform
    west, south, east, north = bounds
    left, right = np.floor((west - x0) / dx), np.ceil((east - x0) / dx)
    top, bottom = np.floor((north - y0) / dy), np.ceil((south - y0) / dy)
    affine = [dx, 0, x0 + left * dx, 0, dy, y0 + top * dy]
    sx, _, tx, _, sy, ty = affine
    request = {
        "dimensions": {"width": int(right - left), "height": int(bottom - top)},
        "affineTransform": {"scaleX": sx, "scaleY": sy, "shearX": 0, "shearY": 0,
                            "translateX": tx, "translateY": ty}, "crsCode": "EPSG:4326",
    }
    return affine, request


def label_grid(name, bounds, background, record=None, scale_m=250, directory=DATA):
    path = directory / f"{name}.npz"
    meta = directory / f"{name}.json"
    if path.exists() and meta.exists():
        return
    fields = {"bbox_wsen": bounds, "basins": HYDRO, "country_boundary": INDIA_BORDER}
    degrees = 0.002245788210298804 * (scale_m / 250)
    transform = [degrees, 0, -180, 0, -degrees, 90]
    image = background
    columns = ["in_india", "subbasin", "main_basin"]
    if record is not None:
        src = ee.Image(ee.ImageCollection(GFD).filter(ee.Filter.eq("id", record)).first())
        projected = src.select("flooded").projection()
        transform = projected.getInfo()["transform"]
        permanent = (src.select("jrc_perm_water").unmask(0, False).toFloat()
                     .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=512)
                     .reproject(projected).rename("permanent_fraction"))
        cols = ["flooded", "clear_views", "clear_perc"]
        image = background.addBands(src.select(cols)).addBands(permanent)
        columns += [*cols, "permanent_fraction"]
        fields.update(src.toDictionary(
            ["id", "dfo_country", "cc", "system:index", "system:time_start", "system:time_end"]
        ).getInfo(), dataset=GFD)
    transform, grid = grid_for(bounds, transform)
    values = ee.data.computePixels({
        "expression": image.select(columns).toDouble().unmask(-9999, False),
        "grid": grid, "bandIds": columns, "fileFormat": "NUMPY_NDARRAY",
    })
    assert list(values.dtype.names) == columns
    np.savez_compressed(path, **{key: values[key] for key in columns})
    fields.update(transform=transform, shape=list(values.shape), nominal_scale_m=scale_m)
    meta.write_text(json.dumps(fields, indent=2) + "\n")
    print(f"Verified grid {name}: {values.shape}.", flush=True)


def basin_background():
    boundary = ee.FeatureCollection(INDIA_BORDER).filter(ee.Filter.eq("ADM0_NAME", "India")).geometry()
    basins = ee.FeatureCollection(HYDRO)
    return (ee.Image.constant(1).clip(boundary).rename("in_india")
            .addBands(basins.reduceToImage(["HYBAS_ID"], ee.Reducer.first()).rename("subbasin"))
            .addBands(basins.reduceToImage(["MAIN_BAS"], ee.Reducer.first()).rename("main_basin")))


def main():
    DATA.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(150_000)
    background = basin_background()
    with ThreadPoolExecutor(max_workers=7) as pool:
        tasks = [pool.submit(label_grid, name, bounds, background, event)
                 for name, (event, bounds) in SECTORS.items()]
        tasks.append(pool.submit(label_grid, "odisha_2020_100m", ODISHA_BOX, background, scale_m=100))
        tasks.extend(pool.submit(download_zenodo, name, checksum) for name, checksum in ZENODO.items())
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
