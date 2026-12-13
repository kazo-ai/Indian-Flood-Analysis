"""Read native GAIA cells and calculate the same circular cover fraction locally."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import isqrt
from pathlib import Path
import time

import ee
import numpy as np
import pandas as pd

from sample import ASSET, BUILT, HERE, RADIUS_M, SNAPSHOT_YEAR, cached_built_india
from extract_common import native_indices, point_values
from sample_rivers import coordinate_digest, digest, save_csv
from sample_built_fraction import built_fraction_image

SIZE = 2048
# The 300 m GAIA kernel includes 305 cells with squared grid offset below 100.
HALO = 9
WIDTHS = tuple((dy, isqrt(99 - dy * dy)) for dy in range(-HALO, HALO + 1))
KERNEL_CELLS = sum(2 * halfwidth + 1 for _, halfwidth in WIDTHS)
assert KERNEL_CELLS == 305


def read_tile(part, info, mask, output):
    if output.exists():
        saved = pd.read_csv(output, index_col="rid", float_precision="round_trip")
        assert saved.index.equals(part.index)
        return saved
    dx, _, x0, _, dy, y0 = info["transform"]
    row0, col0 = int(part.row.min()) - HALO, int(part.col.min()) - HALO
    width = int(part.col.max()) - col0 + HALO + 1
    height = int(part.row.max()) - row0 + HALO + 1
    grid = dict(dimensions=dict(width=width, height=height), crsCode=info["crs"],
                affineTransform=dict(scaleX=dx, scaleY=dy, shearX=0, shearY=0,
                                     translateX=x0 + col0 * dx, translateY=y0 + row0 * dy))
    for attempt in range(4):
        try:
            raster = ee.data.computePixels({"expression": mask, "bandIds": ["impervious"],
                                            "fileFormat": "NUMPY_NDARRAY", "grid": grid})["impervious"]
            break
        except (ee.EEException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    assert raster.shape == (height, width) and raster.max() <= 1
    summed = np.zeros((height, width + 1), dtype=np.uint16)
    np.cumsum(raster, axis=1, dtype=np.uint16, out=summed[:, 1:])
    rr, cc = part.row.to_numpy() - row0, part.col.to_numpy() - col0
    counts = np.zeros(len(part), dtype=np.uint16)
    for offset, halfwidth in WIDTHS:
        counts += summed[rr + offset, cc + halfwidth + 1] - summed[rr + offset, cc - halfwidth]
    result = pd.DataFrame({BUILT: (counts / KERNEL_CELLS).astype(np.float32)}, index=part.index.rename("rid"))
    save_csv(result, output)
    return result


def check_against_earth_engine(data, cells, image, grid, info):
    assert data.index.equals(cells.index)
    nonzero = data.loc[data[BUILT].gt(0)]
    check = pd.concat([data.sample(min(len(data), 96), random_state=42),
                       nonzero.sample(min(len(nonzero), 96), random_state=43)]).index.unique()
    subset = cells.loc[check]
    dx, _, x0, _, dy, y0 = info["transform"]
    centers = pd.DataFrame({"lon": x0 + (subset.col + .5) * dx, "lat": y0 + (subset.row + .5) * dy},
                           index=subset.index)
    reference = point_values(image, grid, [BUILT], centers).reindex(check)
    np.testing.assert_allclose(data.loc[check, BUILT], reference[BUILT], rtol=0, atol=1e-7)
    return len(check)


def sample_built(site, points, *, size=SIZE):
    image, grid = built_fraction_image()
    info = grid.getInfo()
    mask = ee.Image(ASSET).select("change_year_index").gte(2019 - SNAPSHOT_YEAR).unmask(0, False)
    mask = mask.rename("impervious").toByte()
    row, col = native_indices(points, info["transform"])
    cells = pd.DataFrame({"row": row, "col": col}, index=points.index.rename("rid"))
    root = HERE / "built"
    root.mkdir(exist_ok=True)
    identity = coordinate_digest(points)
    version = f"{site}_native_{size}_{identity[:12]}"
    cache = root / version
    cache.mkdir(exist_ok=True)
    old = cached_built_india(points) if site == "india" else pd.DataFrame(columns=[BUILT])
    if site == "india":
        assert old.index.isin(cells.index).all()
        partial = sorted(root.glob("india_remaining_tiles_768_*/tile*.csv"))
        if partial:
            prior = pd.concat([pd.read_csv(file, index_col="rid", float_precision="round_trip") for file in partial])
            assert prior.index.is_unique and prior.index.isin(cells.index).all() and prior.index.intersection(old.index).empty
            old = pd.concat([old, prior])
    needs = cells.loc[~cells.index.isin(old.index)]
    grouped = list(needs.groupby([needs.row // size, needs.col // size]))
    print(f"{site}: {len(old):,} saved points and {len(needs):,} additional points in {len(grouped)} native tiles.", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = [pool.submit(read_tile, part, info, mask, cache / f"tile_{r}_{c}.csv") for (r, c), part in grouped]
        finished = []
        for i, job in enumerate(jobs, 1):
            finished.append(job.result())
            if i % 25 == 0:
                print(site, "native GAIA", i, "/", len(jobs), flush=True)
    data = pd.concat([part for part in [old, *finished] if len(part)]).sort_index()
    assert data.index.is_unique and data.index.equals(cells.index) and data[BUILT].between(0, 1).all()
    # Normalize the CSV formatting of both cache paths to the same grid of fractions.
    data[BUILT] = (np.rint(data[BUILT].to_numpy(dtype=float) * KERNEL_CELLS) / KERNEL_CELLS).astype(np.float32)
    data[BUILT] = data[BUILT].astype(float)
    count = check_against_earth_engine(data, cells, image, grid, info)
    out = root / f"{site}.csv"
    save_csv(data, out)
    meta = dict(asset=ASSET, snapshot_year=SNAPSHOT_YEAR, radius_m=RADIUS_M,
                definition="Share of 305 nominal 30 m GAIA cells in the 300 m circular neighborhood mapped "
                           "as artificially impervious by 2017.",
                grid=info, columns=[BUILT], rows=len(data), previously_verified_rows=len(old),
                verified_direct_point_samples=count, coordinate_sha256=identity, feature_sha256=digest(out))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(site, "GAIA complete.", "Checked", count, "against Earth Engine.", flush=True)


if __name__ == "__main__":
    import argparse
    import os
    from sample import SITES, locations

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("places", nargs="+", choices=("india", *SITES))
    args = parser.parse_args()
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(150_000)
    for site in args.places:
        sample_built(site, locations(site))
