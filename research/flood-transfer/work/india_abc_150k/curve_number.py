"""Sample the average-conditions GCN250 grid using the existing tile reader."""
import os
import ee
import pandas as pd

from fit import HERE
from locations import SITES, locations
from sample_rivers import sample_place

ASSET = "users/jaafarhadi/GCN250/GCN250Average"


if __name__ == "__main__":
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    cn = ee.Image(ASSET).select([0], ["curve_number"])
    grid = cn.projection()
    info = grid.getInfo()
    print(info, flush=True)
    assert info["crs"] == "EPSG:4326"
    cn = cn.updateMask(cn.gt(0).And(cn.lte(100))).toFloat()
    out = HERE / "curve"
    out.mkdir(exist_ok=True)
    for site in ("india", *SITES):
        sample_place(site, cn, grid, info, columns=["curve_number"], directory=out,
                     tile_size=512, locations=locations(site),
                     layer_metadata={"asset": ASSET, "conditions": "average", "valid_range": "(0,100]"})
        values = pd.read_csv(out / f"{site}.csv").curve_number
        assert values.dropna().between(1, 100).all() and values.notna().any()
        print(site, "Curve Number range", values.min(), values.max(), flush=True)
