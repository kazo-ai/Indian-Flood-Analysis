"""Create balanced flood/dry label samples from vetted Indian event grids."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
DATA = HERE / "source"
SAMPLES = HERE / "samples"
COHORTS = {
    "saurashtra_2015": (4050031830, "Saurashtra coastal drainage", "2015-06-24 to 2015-06-29"),
    "chennai_2015": (4050028210, "Chennai coastal drainage", "2015-11-10 to 2015-12-04"),
    "odisha_2020": (4050027100, "Mahanadi delta", "2020-05-22 to 2020-05-30"),
}
MAX_PER_CLASS = 1500


def gfd_masks(grid, geography):
    eligible = (geography & (grid["clear_views"] >= 2) & (grid["clear_perc"] >= 0.20)
                & (grid["permanent_fraction"] >= 0) & (grid["permanent_fraction"] <= 0.10))
    return eligible & (grid["flooded"] == 1), eligible & (grid["flooded"] == 0)


def odisha_fractions(shape, transform):
    output = {}
    for tag, name in (("pre", "OD_pre_binary.tif"), ("post", "OD_post_binary.tif"),
                      ("inundation", "OD_inundation.tif")):
        with rasterio.open(DATA / name) as file:
            dst = np.full(shape, np.nan, dtype=np.float32)
            # Inundation-map gaps mean no mapped flood. Pre/post imagery establishes valid land.
            if tag == "inundation":
                # Count background cells in the inundation fraction.
                dx, _, west, _, dy, north = transform
                height, width = shape
                bounds = from_bounds(west, north + height * dy, west + width * dx, north, file.transform)
                left, top = int(np.floor(bounds.col_off)), int(np.floor(bounds.row_off))
                right = int(np.ceil(bounds.col_off + bounds.width))
                bottom = int(np.ceil(bounds.row_off + bounds.height))
                window = Window(left, top, right - left, bottom - top)
                data = file.read(1, window=window, masked=True)
                source = (data.filled(0) == 1).astype(np.uint8)
                reproject(source, dst, src_transform=file.window_transform(window), src_crs=file.crs,
                          dst_transform=Affine(*transform), dst_crs="EPSG:4326",
                          dst_nodata=np.nan, resampling=Resampling.average, num_threads=2)
            else:
                reproject(rasterio.band(file, 1), dst, dst_transform=Affine(*transform),
                          dst_crs="EPSG:4326", dst_nodata=np.nan,
                          resampling=Resampling.average, num_threads=2)
        output[tag] = dst
    return output


def labelled_cohort(event):
    basin, title, dates = COHORTS[event]
    is_odisha = event == "odisha_2020"
    grid_name = "odisha_2020_100m" if is_odisha else event
    meta = json.loads((DATA / f"{grid_name}.json").read_text())
    grid = np.load(DATA / f"{grid_name}.npz")
    transform = meta["transform"]
    geography = (grid["in_india"] == 1) & (grid["main_basin"] == basin)
    if is_odisha:
        water = odisha_fractions(geography.shape, transform)
        good = geography & np.isfinite(water["pre"]) & np.isfinite(water["post"]) & (water["pre"] <= 0.10)
        flood = good & (water["inundation"] >= 0.50) & (water["post"] >= 0.50)
        dry = good & (water["post"] <= 0.05) & (np.nan_to_num(water["inundation"]) == 0)
        meta["dataset"] = "doi:10.5281/zenodo.4390084"
        meta["screening"] = ("Aggregate the 10 m radar raster to a nominal 100 m label grid. Both dates must be valid "
                             "and pre-event water fraction <= 0.10. Flood: >= 0.50 inundation and post-water. "
                             "Dry: <= 0.05 post-water and zero mapped inundation.")
    else:
        flood, dry = gfd_masks(grid, geography)
        meta["screening"] = ("At least two clear observations, >= 20% clear fraction in the GFD export, "
                             "and <= 10% permanent water. Use the mapped flood and dry classes.")
    assert flood.any()
    distance = distance_transform_edt(~flood)
    scale = 100 if is_odisha else 250
    dry &= (distance >= 500 / scale) & (distance <= 4000 / scale)
    candidates = {1: np.flatnonzero(flood), 0: np.flatnonzero(dry)}
    count = min(MAX_PER_CLASS, *(len(cells) for cells in candidates.values()))
    assert count >= 300, (event, {k: len(v) for k, v in candidates.items()})
    rng = np.random.default_rng(42)
    selected = [rng.choice(candidates[y], size=count, replace=False) for y in (0, 1)]
    row, col = np.unravel_index(np.concatenate(selected), geography.shape)
    dx, _, x0, _, dy, y0 = transform
    frame = pd.DataFrame({
        "lon": x0 + (col + 0.5) * dx,
        "lat": y0 + (row + 0.5) * dy,
        "flooded": np.repeat([0, 1], count),
        "event": event,
        "region": title,
        "hydrobasins_main_basin": basin,
        "source_row": row,
        "source_col": col,
    }).sort_values(["source_row", "source_col"]).reset_index(drop=True)
    assert not frame.duplicated(["source_row", "source_col"]).any()
    assert geography[row, col].all()
    frame.index.name = "rid"
    meta.update(
        event=event, basin=title, dates=dates, main_basin=basin,
        pre_selection_flood_cells=int(flood.sum()), pre_selection_dry_cells=int(dry.sum()),
        sample_flood=count, sample_dry=count, random_seed=42,
        nominal_scale_m=scale,
        control_distance="0.5–4 km in nominal pixel units from the nearest eligible flood cell",
    )
    return frame, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", nargs="+", choices=COHORTS)
    SAMPLES.mkdir(exist_ok=True)
    for event in parser.parse_args().events:
        frame, meta = labelled_cohort(event)
        frame.to_csv(SAMPLES / f"{event}_labels.csv")
        (SAMPLES / f"{event}_labels.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{event}: {len(frame):,} samples, {meta['pre_selection_flood_cells']:,} eligible flood cells.", flush=True)


if __name__ == "__main__":
    main()
