"""Build the 100 m terrain-depression fraction for second-pass candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys

from data import (HERE, WORK, SITES, RULE, LOWER_RUN, MIN_SCORES, LOWER_MIN_SCORES, RADIUS_M, MIN_DEPTH_M,
                  MIN_COVERAGE, FRACTION, digest, eligible, external, india, paths, write_csv, write_json)

sys.path.insert(0, str(WORK / "india_e_urban_hydrology"))
from sample_hydrology import DEPRESSION, FABDEM, MISSING, OUT as EXISTING, kernels, read, sources
from sample_rivers import coordinate_digest
from extract_common import native_indices
import ee
import numpy as np
import pandas as pd

EARTH_M = 6_371_008.8
HALO = 64


def sample_circle(depth, row, col, lon, lat, transform, row0, col0):
    dx, _, x0, _, dy, y0 = transform
    # Wider offsets capture all 100 m neighbors even at the highest study latitude.
    row_offset = int(np.ceil(RADIUS_M / (EARTH_M * np.deg2rad(abs(dy))))) + 1
    col_offset = int(np.ceil(RADIUS_M / (EARTH_M * np.deg2rad(dx) * np.cos(np.deg2rad(np.abs(lat).max()))))) + 1
    rr, cc = np.mgrid[-row_offset:row_offset + 1, -col_offset:col_offset + 1]
    rows, cols = row[:, None] + rr.ravel(), col[:, None] + cc.ravel()
    lats = np.deg2rad(y0 + (row0 + rows + .5) * dy)
    lons = np.deg2rad(x0 + (col0 + cols + .5) * dx)
    origin_lat, origin_lon = np.deg2rad(lat[:, None]), np.deg2rad(lon[:, None])
    haversine = (np.sin((lats - origin_lat) / 2) ** 2
                 + np.cos(lats) * np.cos(origin_lat) * np.sin((lons - origin_lon) / 2) ** 2)
    near = haversine <= np.sin(RADIUS_M / (2 * EARTH_M)) ** 2
    values = depth[rows, cols]
    valid = near & np.isfinite(values)
    weights = np.cos(lats)
    total_area = (near * weights).sum(axis=1)
    valid_area = (valid * weights).sum(axis=1)
    ponding_area = ((valid & (values >= MIN_DEPTH_M)) * weights).sum(axis=1)
    assert (total_area > 0).all()
    coverage = valid_area / total_area
    fraction = np.full(len(row), np.nan)
    np.divide(ponding_area, valid_area, out=fraction, where=coverage >= MIN_COVERAGE)
    return fraction, coverage


def sample_tile(part, selected, image, transform, bands, library, cache):
    if cache.exists():
        saved = pd.read_csv(cache, index_col="rid", float_precision="round_trip")
        assert saved.index.equals(selected.index)
        return saved
    dx, _, x0, _, dy, y0 = transform
    row0 = int(part.row.min()) - HALO
    col0 = int(part.col.min()) - HALO
    height = int(part.row.max()) - row0 + HALO + 1
    width = int(part.col.max()) - col0 + HALO + 1
    grid = dict(dimensions=dict(width=width, height=height), crsCode="EPSG:4326",
                affineTransform=dict(scaleX=dx, scaleY=dy, shearX=0, shearY=0,
                                     translateX=x0 + col0 * dx, translateY=y0 + row0 * dy))
    values = read(image, grid, bands)
    assert values.shape == (height, width)
    raster = np.ascontiguousarray(values["elevation"], dtype=np.float32)
    depth = np.empty(raster.shape, dtype=np.float32)
    library.depression_depth(raster, height, width, MISSING, depth)
    rr, cc = selected.row.to_numpy() - row0, selected.col.to_numpy() - col0
    fraction, coverage = sample_circle(depth, rr, cc, selected.lon.to_numpy(), selected.lat.to_numpy(),
                                       transform, row0, col0)
    result = pd.DataFrame({FRACTION: fraction, "terrain_coverage": coverage, DEPRESSION: depth[rr, cc]},
                          index=selected.index.rename("rid"))
    write_csv(result, cache, index=True)
    return result


def reusable_samples(site, points, coords, targets, roster_hash):
    out, receipt = paths(site)
    old = json.loads(receipt.read_text())
    assert old["roster_coordinate_sha256"] == roster_hash and old["feature_sha256"] == digest(out)
    assert (old["radius_m"], old["minimum_depth_m"], old["minimum_coverage"], old["tile_halo"]) == (
        RADIUS_M, MIN_DEPTH_M, MIN_COVERAGE, HALO)
    old_targets = points.index[eligible(points, old["minimum_a_score"])]
    assert old["target_coordinate_sha256"] == coordinate_digest(coords.loc[old_targets])
    data = pd.read_csv(out, index_col="rid", dtype={"rid": int}, float_precision="round_trip")
    assert data.index.equals(old_targets.sort_values()) and len(data) == old["rows"]
    return data.loc[data.index.intersection(targets)]


def sample(site, points, coords, minimum, layer, library, run=HERE):
    out, receipt = paths(site, run)
    out.parent.mkdir(parents=True, exist_ok=True)
    image, transform, bands, _, size = layer
    targets = points.index[eligible(points, minimum)]
    target_coords = coords.loc[targets]
    target_hash = coordinate_digest(target_coords)
    full_hash = coordinate_digest(coords)
    if out.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old["target_coordinate_sha256"] == target_hash and old["feature_sha256"] == digest(out):
            saved = pd.read_csv(out, usecols=["rid"])
            if saved.rid.to_list() == sorted(targets):
                print(site, "reusing checked ponding samples", flush=True)
                return

    reused = reusable_samples(site, points, coords, targets, full_hash) if run != HERE else None
    outstanding = targets.difference(reused.index, sort=False) if reused is not None else targets
    new_hash = coordinate_digest(coords.loc[outstanding])
    cache = out.parent / f"{site}_{full_hash[:12]}_{new_hash[:12]}"
    cache.mkdir(exist_ok=True)
    row, col = native_indices(coords, transform)
    group = coords.assign(row=row, col=col)
    grouped = []
    for (r, c), part in group.groupby([row // size, col // size]):
        selected = part.loc[part.index.isin(outstanding)]
        if len(selected):
            grouped.append((part, selected, cache / f"{r}_{c}.csv"))
    print(f"{site}: {len(targets):,} candidates, {len(outstanding):,} new samples across {len(grouped)} terrain tiles.",
          flush=True)
    with ThreadPoolExecutor(max_workers=14) as pool:
        jobs = [pool.submit(sample_tile, part, selected, image, transform, bands, library, file)
                for part, selected, file in grouped]
        blocks = [reused] if reused is not None and len(reused) else []
        for step, job in enumerate(jobs, 1):
            blocks.append(job.result())
            if step % 25 == 0:
                print(site, step, "/", len(jobs), flush=True)
    results = (pd.concat(blocks).sort_index() if blocks else
               pd.DataFrame(columns=[FRACTION, "terrain_coverage", DEPRESSION],
                            index=targets.rename("rid"), dtype=float))
    assert results.index.equals(targets.sort_values())
    assert results[FRACTION].dropna().between(0, 1).all()

    # Compare fill depths at matching FABDEM cell centers.
    prior = EXISTING / DEPRESSION / f"{site}.csv"
    previous_receipt = json.loads(prior.with_suffix(".json").read_text())
    assert previous_receipt["coordinate_sha256"] == full_hash and previous_receipt["feature_sha256"] == digest(prior)
    previous = pd.read_csv(prior, index_col="rid", float_precision="round_trip")[DEPRESSION]
    np.testing.assert_allclose(results[DEPRESSION], previous.loc[results.index], atol=1e-6, rtol=1e-7, equal_nan=True)
    write_csv(results, out, index=True)
    write_json(dict(asset=FABDEM, radius_m=RADIUS_M, minimum_depth_m=MIN_DEPTH_M, minimum_coverage=MIN_COVERAGE,
                    minimum_a_score=minimum, tile_halo=HALO, rows=len(results), missing=int(results[FRACTION].isna().sum()),
                    reused_rows=len(targets) - len(outstanding),
                    roster_coordinate_sha256=full_hash, target_coordinate_sha256=target_hash,
                    previous_center_depth_sha256=digest(prior), feature_sha256=digest(out)), receipt)
    print(site, "checked", len(results), "terrain samples against the archived center depths.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("places", nargs="+", choices=("india", *SITES))
    parser.add_argument("--lower-floor", action="store_true")
    args = parser.parse_args()
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(150_000)
    library, layer = kernels(), sources("depression")
    run = LOWER_RUN if args.lower_floor else HERE
    for site in args.places:
        if site == "india":
            points, coords, _ = india()
            minimum = min(LOWER_MIN_SCORES if args.lower_floor else MIN_SCORES)
        else:
            setting = json.loads((run / RULE.name).read_text())
            assert setting["selected"]["enabled"], "The Indian search retained A without a second pass."
            minimum = setting["selected"]["minimum_a_score"]
            points, coords = external(site)
        sample(site, points, coords, minimum, layer, library, run)
