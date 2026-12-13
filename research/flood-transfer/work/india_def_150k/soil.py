"""HiHydroSoil 2.0 topsoil saturated hydraulic conductivity as a permeability proxy."""
import os
import ee
import pandas as pd
from features import HERE, ROSTERS, SOIL, locations
from sample_rivers import sample_place

ASSET = "projects/sat-io/open-datasets/HiHydroSoilv2_0/ksat/Ksat_0-5cm_M_250m"

if __name__ == "__main__":
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(180_000)
    raw = ee.Image(ASSET).select("b1")
    grid = raw.projection()
    info = grid.getInfo()
    layer = raw.updateMask(raw.gt(0)).multiply(0.0001).rename(SOIL).toFloat()
    for site in ROSTERS:
        sample_place(site, layer, grid, info, columns=[SOIL], directory=HERE / "soil",
                     tile_size=512, locations=locations(site),
                     layer_metadata={"asset": ASSET, "depth_cm": [0, 5], "scale_factor": 0.0001})
        v = pd.read_csv(HERE / "soil" / f"{site}.csv")[SOIL].dropna()
        assert len(v) and v.between(0, 1500).all()
        print(site, "Ksat", v.min(), v.max(), flush=True)
