"""Sample the normalized MERIT channel length layer for conversion to density."""
import os
import ee
import pandas as pd

from features import DENSITY, HERE, ROSTERS, locations
from sample_rivers import sample_place

ASSET = "MERIT/Hydro/v1_0_1"
RADIUS = 2000
CHANNEL_KM2 = 1

def build_layer():
    hydro = ee.Image(ASSET)
    area = hydro.select("upa")
    direction = hydro.select("dir")
    grid = area.projection()
    info = grid.getInfo()
    dx, _, _, _, dy, _ = info["transform"]
    assert info["crs"] == "EPSG:4326"
    lat = ee.Image.pixelLonLat().select("latitude").reproject(grid)
    width = lat.multiply(0.017453292519943295).cos().multiply(dx * 111195.08)
    height = ee.Image.constant(abs(dy) * 111195.08).reproject(grid)
    diagonal = width.hypot(height)
    horizontal = direction.eq(1).Or(direction.eq(16))
    vertical = direction.eq(4).Or(direction.eq(64))
    diagonals = direction.eq(2).Or(direction.eq(8)).Or(direction.eq(32)).Or(direction.eq(128))
    length = (diagonal.where(horizontal, width).where(vertical, height)
              .multiply(horizontal.Or(vertical).Or(diagonals)).multiply(area.gte(CHANNEL_KM2))
              .unmask(0, False).reproject(grid))
    length_km = length.reduceNeighborhood(ee.Reducer.sum(), ee.Kernel.circle(RADIUS, "meters", normalize=True),
                                          inputWeight="kernel", skipMasked=False).divide(1000)
    layer = (length_km.divide(3.141592653589793 * (RADIUS / 1000) ** 2)
             .updateMask(area.mask()).rename(DENSITY).reproject(grid).toFloat())
    return layer, grid, info


if __name__ == "__main__":
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    layer, grid, info = build_layer()
    for site in ROSTERS:
        sample_place(site, layer, grid, info, columns=[DENSITY], directory=HERE / "density",
                     tile_size=512, locations=locations(site),
                     layer_metadata={"asset": ASSET, "radius_m": RADIUS, "min_upstream_km2": CHANNEL_KM2,
                                     "units": "normalized kernel mean channel length divided by circle area"})
        v = pd.read_csv(HERE / "density" / f"{site}.csv")[DENSITY].dropna()
        assert len(v) and v.between(0, 16).all()
