"""Sample historical built-up cover and nearest-road distance on frozen rosters."""
import argparse
import json
import os
from pathlib import Path
import sys

import ee
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK / "india_def_150k"), str(WORK / "built_fraction")]
from features import locations, sample_file
from sample_built_fraction import ASSET, FEATURE, RADIUS_M, SNAPSHOT_YEAR, built_fraction_image
from sample_rivers import coordinate_digest, digest, sample_place, save_csv
from benchmark_locked import DEFAULT_INDIA

BUILT = FEATURE
ROADS = "nearest_grip_road_m"
SITES = ("laos", "yeoju", "england", "sao_paulo")
CAP_M = 5000
REGIONS = {
    "india": ("South-East-Asia", "Middle-East-Central-Asia"),
    "laos": ("South-East-Asia",),
    "yeoju": ("South-East-Asia",),
    "england": ("Europe",),
    "sao_paulo": ("Central-South-America",),
}
DRAWINGS = "projects/sat-io/open-datasets/GRIP4"
FEATURES = {"built": BUILT, "roads": ROADS}


def cached_built_india(points):
    root = WORK / "built_fraction/sampled"
    path = root / "india_built_fraction.csv"
    original = json.loads((root / "metadata.json").read_text())
    assert original["input_sha256"] == digest(DEFAULT_INDIA)
    assert original["feature_sha256"] == digest(path)
    assert original["snapshot_year"] == SNAPSHOT_YEAR and original["neighborhood_radius_m"] == RADIUS_M
    built = pd.read_csv(path, index_col="rid", float_precision="round_trip")
    source = pd.read_csv(DEFAULT_INDIA, usecols=["lon", "lat"])[["lon", "lat"]]
    np.testing.assert_allclose(points.loc[built.index], source, rtol=0, atol=1e-12)
    assert list(built) == [BUILT] and built[BUILT].between(0, 1).all()
    return built


def sample(key, site):
    points = locations(site)
    directory = HERE / key
    directory.mkdir(exist_ok=True)
    name = FEATURES[key]
    if key == "built":
        image, grid = built_fraction_image()
        metadata = {"asset": ASSET, "snapshot_year": SNAPSHOT_YEAR, "radius_m": RADIUS_M,
                    "definition": "Share of nominal 30 m GAIA cells mapped as artificially impervious by 2017 "
                                  "within a 300 m circular neighborhood."}
        size = 768
        missing_points = points
        label = site
        if site == "india":
            cached = cached_built_india(points)
            missing_points = points.loc[~points.index.isin(cached.index)]
            label = "india_remaining"
        sample_place(label, image, grid, grid.getInfo(), columns=[name], directory=directory,
                     tile_size=size, layer_metadata=metadata, locations=missing_points)
        if site == "india":
            added, _, _ = sample_file(label, directory=directory, columns=[name], locations=missing_points)
            data = pd.concat([cached, added]).sort_index()
            assert data.index.is_unique and data.index.equals(points.index) and data[BUILT].between(0, 1).all()
            out = directory / "india.csv"
            save_csv(data, out)
            partial = json.loads((directory / f"{label}.json").read_text())
            receipt = dict(partial, coordinate_sha256=coordinate_digest(points), feature_sha256=digest(out),
                           rows=len(points), previously_verified_rows=len(cached))
            out.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        assets = [f"{DRAWINGS}/{region}" for region in REGIONS[site]]
        collections = [ee.FeatureCollection(asset) for asset in assets]
        roads = ee.FeatureCollection(collections).flatten()
        # Evaluate distances at 90 m hydrography cell centers.
        grid = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").projection()
        image = roads.distance(searchRadius=CAP_M, maxError=5).unmask(CAP_M, False).rename(ROADS).toFloat()
        metadata = {"assets": assets, "source": "Global Roads Inventory Project (GRIP4, published 2018)",
                    "definition": "Straight-line distance in metres from the nominal 90 m grid-cell center "
                                  "to the closest mapped GRIP4 road polyline, capped at 5 km.",
                    "cap_m": CAP_M}
        sample_place(site, image, grid, grid.getInfo(), columns=[name], directory=directory,
                     tile_size=256, layer_metadata=metadata, locations=points)
    data, _, _ = sample_file(site, directory=directory, columns=[name], locations=points)
    assert data[name].between(0, 1 if key == "built" else CAP_M).all()
    assert data[name].nunique() > 10, "Layer lacks variation on this site's points."
    print(site, name, data[name].describe().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=tuple(FEATURES))
    parser.add_argument("places", nargs="+", choices=("india", *SITES))
    args = parser.parse_args()
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(150_000)
    for place in args.places:
        sample(args.key, place)
