"""Sample a geomorphic floodplain and two modeled flood-depth attributes."""
import argparse
import os
from pathlib import Path
import sys

import ee
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SAMPLED = HERE / "sampled"
FLOODPLAIN = "IAHS/GFPLAIN250/v0"
RIVER = "JRC/CEMS_GLOFAS/FloodHazard/v2_1"
COAST = "WRI/Aqueduct_Flood_Hazard_Maps/V2"
COLUMNS = ["geomorphic_floodplain_fraction_750m", "modeled_river_depth_20yr", "modeled_coastal_depth_100yr"]
sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_rivers import PLACES, sample_place


def build_layers():
    extent = ee.Image(FLOODPLAIN).select("flood")
    grid = extent.projection()
    # The valid footprint of the constant-zero band marks modeled floodplain.
    floodplain = (extent.mask().unmask(0, False).gt(0).toFloat()
                  .focalMean(radius=750, kernelType="circle", units="meters").rename(COLUMNS[0]))
    river_tiles = ee.ImageCollection(RIVER).filterBounds(ee.Geometry.Rectangle([65, 0, 133, 43]))
    assert river_tiles.size().getInfo() > 0
    river = river_tiles.select("RP20_depth").mosaic().unmask(0, False)
    suspect = river_tiles.select("spurious_depth_category").mosaic().unmask(0, False)
    river = river.updateMask(suspect.eq(0)).rename(COLUMNS[1])
    coastal = (ee.ImageCollection(COAST).filter(ee.Filter.eq("climatescenario", "historical"))
               .filter(ee.Filter.eq("floodtype", "inuncoast")).filter(ee.Filter.eq("returnperiod", 100))
               .filter(ee.Filter.eq("subsidence", "nosub")))
    assert coastal.size().getInfo() == 1
    coast_source = ee.Image(coastal.first())
    coast_id = coast_source.get("system:index").getInfo()
    coast = coast_source.select("inundation_depth").unmask(0, False).rename(COLUMNS[2])
    metadata = {"floodplain_asset": FLOODPLAIN, "floodplain_radius_m": 750, "river_asset": RIVER,
                "river_band": "RP20_depth", "coastal_asset": COAST, "coastal_image": coast_id,
                "depth_units": "m", "depth_no_modeled_inundation": 0,
                "spurious_river_depths_treated_as_missing": True}
    return floodplain.addBands([river, coast]).reproject(grid).toFloat(), grid, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("places", nargs="+", choices=("india", *PLACES))
    args = parser.parse_args()
    SAMPLED.mkdir(exist_ok=True)
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    image, grid, metadata = build_layers()
    info = grid.getInfo()
    for place in args.places:
        sample_place(place, image, grid, info, columns=COLUMNS, directory=SAMPLED, tile_size=384,
                     layer_metadata=metadata)
        sampled = pd.read_csv(SAMPLED / f"{place}.csv", usecols=COLUMNS)
        assert sampled[COLUMNS[0]].dropna().between(0, 1).all()
        assert sampled[COLUMNS[1]].dropna().between(0, 199).all()
        assert sampled[COLUMNS[2]].dropna().ge(0).all()
        print(f"{place}: positive modeled river depths on {sampled[COLUMNS[1]].gt(0).sum()} rows, "
              f"coastal depths on {sampled[COLUMNS[2]].gt(0).sum()} rows", flush=True)
