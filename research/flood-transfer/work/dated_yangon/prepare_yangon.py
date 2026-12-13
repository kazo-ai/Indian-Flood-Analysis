"""Build balanced, dated wet/dry samples inside the Yangon study region."""
import json
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import binary_erosion, distance_transform_edt

from prepare_india import DATA, digest
from retrieve_yangon_radar import EVENTS, SOURCE

MAX_PER_CLASS = 750
MIN_PER_CLASS = 100
COPERNICUS = {
    "yangon_west_2015": ("EMSR130_11YANGONWEST_DELINEATION_OVERVIEW-MONIT01_v3_vector.zip", "2015-08-15",
                         "Yangon West", 95.962, 17.021, "08/15/2015 Sentinel-1 from source polygon attributes"),
    "yangon_east_2015": ("EMSR130_12YANGONEAST_DELINEATION_OVERVIEW_v1_vector.zip", "2015-09-04",
                         "Yangon East", 96.411, 17.106, "Sentinel-1A 2015-09-04 11:46 UTC from map legend"),
}


def thin(mask, seed):
    cells = np.argwhere(mask)
    order = np.random.default_rng(seed).permutation(len(cells))
    tiles = (cells[order] // 3)
    _, first = np.unique(tiles, axis=0, return_index=True)
    return cells[order[np.sort(first)]]


def balanced_cells(flood, dry):
    wet_cells, dry_cells = thin(flood, 42), thin(dry, 43)
    count = min(MAX_PER_CLASS, len(wet_cells), len(dry_cells))
    if count < MIN_PER_CLASS:
        return None, count
    cells = np.concatenate([wet_cells[:count], dry_cells[:count]])
    return pd.DataFrame(dict(source_row=cells[:, 0], source_col=cells[:, 1],
                             flooded=np.repeat([1, 0], count))), count


def radar_points(event):
    path = SOURCE / f"{event}.json"
    if not path.exists():
        return None, dict(event=event, status="no eligible radar acquisition")
    meta = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as grid:
        valid = (grid["in_yangon"] == 1) & (grid["valid_fraction"] >= .80)
        flood = valid & (grid["new_water_fraction"] >= .50)
        separation = distance_transform_edt(~flood)
        dry = valid & (grid["dry_fraction"] >= .80) & (separation >= 5) & (separation <= 40)
    table, count = balanced_cells(flood, dry)
    event_info = dict(event=event, anchor=meta["radar_day"], region=meta["region"],
                      lon=meta["anchor_lon_lat"][0], lat=meta["anchor_lon_lat"][1],
                      source="Sentinel-1 change detection", observation=" | ".join(meta["post_images"]),
                      eligible_flood=int(flood.sum()), eligible_dry=int(dry.sum()), retained_per_class=count,
                      input_sha256=digest(path.with_suffix(".npz")))
    if table is None:
        return None, dict(**event_info, status="too few spatially thinned cells")
    dx, _, x0, _, dy, y0 = meta["transform"]
    table["lon"] = x0 + (table.source_col + .5) * dx
    table["lat"] = y0 + (table.source_row + .5) * dy
    return table.assign(event=event), dict(**event_info, status="used")


def read_vector(path, suffix):
    with ZipFile(path) as archive:
        name = next(item for item in archive.namelist() if item.endswith(f"_{suffix}.shp"))
    return gpd.read_file(f"zip://{path.resolve()}!{name}")


def copernicus_points(event, boundary):
    filename, day, region, lon, lat, observed = COPERNICUS[event]
    archive = SOURCE / filename
    flood = read_vector(archive, "crisis_information_poly")
    assert set(flood.interpret) == {"Flooded Area"}
    dated = flood.src_date.dropna()
    if len(dated):
        assert set(pd.to_datetime(dated).dt.strftime("%Y-%m-%d")) == {day}
    assert flood.crs.is_projected
    aoi = read_vector(archive, "area_of_interest").to_crs(flood.crs)
    domain = aoi.geometry.union_all().intersection(boundary.to_crs(flood.crs).geometry.union_all())
    water = read_vector(archive, "hydrography_poly").to_crs(flood.crs)
    # Rice fields in this layer are land-use polygons. The reference-water class is excluded.
    perennial = water[water.txt.fillna("").str.casefold().ne("rice field")]
    left, bottom, right, top = domain.bounds
    origin_x, origin_y = np.floor(left/100)*100, np.ceil(top/100)*100
    width = int(np.ceil((right-origin_x)/100))
    height = int(np.ceil((origin_y-bottom)/100))
    transform = from_origin(origin_x, origin_y, 100, 100)

    def mask(series):
        return rasterize(series, out_shape=(height, width), transform=transform, dtype="uint8").astype(bool)

    inside = mask([domain])
    water_mask = mask(perennial.geometry.make_valid())
    inundation = mask(flood.geometry.make_valid())
    wet = inside & ~water_mask & binary_erosion(inundation)
    separation = distance_transform_edt(~inundation)
    dry = inside & ~water_mask & (separation >= 5) & (separation <= 40)
    table, count = balanced_cells(wet, dry)
    event_info = dict(event=event, anchor=day, region=region, lon=lon, lat=lat,
                      source="Copernicus EMSR130 flood polygons", observation=observed,
                      eligible_flood=int(wet.sum()), eligible_dry=int(dry.sum()), retained_per_class=count,
                      input_sha256=digest(archive), vector_archive=filename)
    if table is None:
        return None, dict(**event_info, status="too few spatially thinned cells")
    x = origin_x + (table.source_col + .5) * 100
    y = origin_y - (table.source_row + .5) * 100
    table["lon"], table["lat"] = Transformer.from_crs(flood.crs, 4326, always_xy=True).transform(x, y)
    np.savez_compressed(SOURCE / f"{event}_masks.npz", flood=wet, dry=dry)
    return table.assign(event=event), dict(**event_info, status="used")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    boundary = gpd.read_file(SOURCE / "yangon_boundary.geojson")
    batches = [copernicus_points(event, boundary) for event in COPERNICUS]
    batches.extend(radar_points(event) for event in EVENTS)
    points = pd.concat([points for points, _ in batches if points is not None], ignore_index=True)
    points.index.name = "rid"
    receipts = pd.DataFrame([receipt for _, receipt in batches])
    assert not points.duplicated(["event", "source_row", "source_col"]).any()
    counts = points.groupby(["event", "flooded"]).size().unstack()
    assert counts[0].equals(counts[1]) and len(counts) >= 2
    points.to_csv(DATA / "yangon_locations.csv")
    receipts.to_csv(DATA / "yangon_candidates.csv", index=False)
    receipts[receipts.status.eq("used")].to_csv(DATA / "yangon_events.csv", index=False)
    print(receipts[["event", "anchor", "source", "eligible_flood", "retained_per_class", "status"]].to_string(index=False))
