"""Sample a geomorphic floodplain map and pre-2000 Landsat water classes."""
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
HISTORY = "JRC/GSW1_4/YearlyHistory"
COLUMNS = ["geomorphic_floodplain_fraction_750m", "historical_seasonal_water_fraction",
           "historical_permanent_water_fraction"]
METADATA = {"floodplain_asset": FLOODPLAIN, "yearly_water_asset": HISTORY, "water_years": [1984, 1999],
            "floodplain_radius_m": 750, "min_equivalent_years_of_water_data": 4}
sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_rivers import PLACES, sample_place


def water_indicators(image):
    water = image.select("waterClass").unmask(0, False)
    return ee.Image.cat([water.eq(2).rename("seasonal"), water.eq(3).rename("permanent"),
                         water.gt(0).rename("observed")]).toFloat()


def build_layers():
    extent = ee.Image(FLOODPLAIN).select("flood")
    grid = extent.projection()
    # In this asset the floodplain is the valid footprint of a constant-zero band.
    floodplain = (extent.mask().unmask(0, False).gt(0).toFloat()
                  .focalMean(radius=750, kernelType="circle", units="meters").rename(COLUMNS[0]))
    years = ee.ImageCollection(HISTORY).filterDate("1984-01-01", "2000-01-01")
    assert sorted(years.aggregate_array("year").getInfo()) == list(range(1984, 2000))
    landsat_grid = ee.Image(years.first()).select("waterClass").projection()
    years_by_class = years.map(water_indicators).sum().setDefaultProjection(landsat_grid)
    coarse = years_by_class.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=512).reproject(grid)
    observed = coarse.select("observed")
    frequency = coarse.select(["seasonal", "permanent"]).divide(observed).updateMask(observed.gte(4))
    return floodplain.addBands(frequency.rename(COLUMNS[1:])).reproject(grid).toFloat(), grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("places", nargs="+", choices=("india", *PLACES))
    parser.add_argument("--tile-size", type=int, default=192)
    args = parser.parse_args()
    SAMPLED.mkdir(exist_ok=True)
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    image, grid = build_layers()
    info = grid.getInfo()
    for place in args.places:
        sample_place(place, image, grid, info, columns=COLUMNS, directory=SAMPLED, tile_size=args.tile_size,
                     layer_metadata=METADATA)
        sampled = pd.read_csv(SAMPLED / f"{place}.csv", usecols=COLUMNS)
        for column in COLUMNS:
            observed = sampled[column].dropna()
            assert len(observed) and observed.between(0, 1).all()
        water = sampled[COLUMNS[1:]].dropna()
        assert water.sum(axis=1).le(1.000001).all()
