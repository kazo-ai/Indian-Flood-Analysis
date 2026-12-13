"""Recover WGS84 sample locations and verify labels from the Sylhet release."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.io import MemoryFile
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ARCHIVE = DATA / "sylhet_part1.zip"
ROOT = "Sylhet_flood_susceptibility_data_code/"
FLOOD = ROOT + "data/rasters/flood2022_fraction_90m.tif"
WATER = ROOT + "data/rasters/permanent_water_fraction_90m.tif"


def md5(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "md5").hexdigest()


def main():
    assert md5(ARCHIVE) == "a13cbb61c0dc09d5ddbe2ea20b80a386"
    with ZipFile(ARCHIVE) as z:
        sample = pd.read_csv(io.BytesIO(z.read(ROOT + "results/train_sample.csv")),
                             usecols=["y", "row", "col", "block", "district_id"])
        rows, cols = sample.row.to_numpy(), sample.col.to_numpy()
        assert not sample.duplicated(["row", "col"]).any()
        assert np.array_equal(np.bincount(sample.y), [10_000, 10_000])
        with MemoryFile(z.read(FLOOD)) as mem, mem.open() as flood:
            assert flood.crs.to_epsg() == 32646 and flood.res == (90.0, 90.0)
            flood_fraction = flood.read(1, masked=True)[rows, cols]
            assert not np.ma.getmaskarray(flood_fraction).any()
            assert np.array_equal(flood_fraction >= .5, sample.y == 1)
            east, north = rasterio.transform.xy(flood.transform, rows, cols, offset="center")
            grid = flood.crs, flood.transform, flood.shape
            lon, lat = Transformer.from_crs(flood.crs, 4326, always_xy=True).transform(east, north)
        with MemoryFile(z.read(WATER)) as mem, mem.open() as water:
            assert (water.crs, water.transform, water.shape) == grid
            water_fraction = water.read(1, masked=True)[rows, cols]
            assert not np.ma.getmaskarray(water_fraction).any() and (water_fraction < .5).all()

    india = pd.read_csv(HERE.parent / "repo/data/processed/flood_dataset.csv", usecols=["lat", "lon"])
    # Unit sphere chord nearest neighbor, then convert to arc length.
    def sphere(lon, lat):
        x, y = np.deg2rad(lon), np.deg2rad(lat)
        return np.c_[np.cos(y)*np.cos(x), np.cos(y)*np.sin(x), np.sin(y)]
    distances, _ = cKDTree(sphere(india.lon, india.lat)).query(sphere(lon, lat))
    distances_km = 6371.0 * 2 * np.arcsin(np.clip(distances / 2, 0, 1))
    points = pd.DataFrame({
        "point_id": [f"r{r}_c{c}" for r, c in zip(rows, cols)], "lon": lon, "lat": lat,
        "flood": sample.y, "block": sample.block, "district_id": sample.district_id,
        "flood_fraction": flood_fraction, "permanent_water_fraction": water_fraction,
    })
    points.to_csv(DATA / "test_locations.csv", index=False)
    info = {"country": "Bangladesh", "site": "Sylhet haor basin", "flood_year": 2022,
            "doi": "10.5281/zenodo.23334392", "archive_md5": md5(ARCHIVE),
            "num_cells": len(points), "flood_cells": int(sample.y.sum()), "grid_spacing_m": 90,
            "source_rows": "results/train_sample.csv", "min_distance_to_india_train_km": float(distances_km.min()),
            "num_observed_blocks": int(sample.block.nunique()), "lon_bounds": [float(min(lon)), float(max(lon))],
            "lat_bounds": [float(min(lat)), float(max(lat))]}
    (DATA / "dataset_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
