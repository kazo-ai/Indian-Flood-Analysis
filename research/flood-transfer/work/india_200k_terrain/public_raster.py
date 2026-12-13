"""Read public terrain masks over complete, published Indian flood-event raster windows."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import ee
import numpy as np

from design import PROFILES
from public_gfd import bounded_terrain, match

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = HERE / "public_terrain_masks"
FOLDERS = ("india_basin_expansion", "more_india_events", "india_events_round3", "india_events_round4",
           "india_events_100k", "india_events_150k", HERE.name)
ASSETS = {"COPERNICUS/S1_GRD", "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"}


def event_grids():
    seen = set()
    for folder in FOLDERS:
        for meta_path in sorted((WORK / folder / "source").glob("*.json")):
            data = json.loads(meta_path.read_text())
            if isinstance(data, dict) and data.get("dataset") in ASSETS and "shape" in data:
                grid_path = meta_path.with_suffix(".npz")
                if grid_path.is_file() and meta_path.stem not in seen:
                    seen.add(meta_path.stem)
                    yield meta_path.stem, grid_path, data


def read_event(key, metadata, image):
    out = OUT / f"{key}.npz"
    if out.exists():
        return
    xscale, _, x0, _, yscale, y0 = metadata["transform"]
    height, width = metadata["shape"]
    masks = np.empty((height, width), dtype=np.uint8)
    for i in range(0, height, 384):
        for j in range(0, width, 384):
            nr, nc = min(384, height - i), min(384, width - j)
            grid = dict(dimensions={"width": nc, "height": nr}, crsCode="EPSG:4326",
                        affineTransform=dict(scaleX=xscale, scaleY=yscale, shearX=0, shearY=0,
                                             translateX=x0 + j * xscale, translateY=y0 + i * yscale))
            request = {"expression": image, "grid": grid, "bandIds": ["terrain_mask"], "fileFormat": "NUMPY_NDARRAY"}
            for attempt in range(4):
                try:
                    masks[i:i + nr, j:j + nc] = ee.data.computePixels(request)["terrain_mask"]
                    break
                except ee.EEException as exc:
                    if attempt == 3 or "Too Many Requests" not in str(exc):
                        raise
                    time.sleep(4 * 2 ** attempt)
    assert masks.max() <= 3
    draft = out.with_suffix(".tmp")
    with draft.open("wb") as stream:
        np.savez_compressed(stream, mask=masks)
    draft.replace(out)
    print(key, masks.shape, int((masks & 1).sum()), int(((masks & 2) > 0).sum()), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    ee.Initialize(project=os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india"))
    ee.data.setDeadline(120_000)
    terrain, _ = bounded_terrain()
    masks = [match(terrain, limits).unmask(0, False) for limits in PROFILES.values()]
    image = masks[0].add(masks[1].multiply(2)).rename("terrain_mask").toByte()
    events = list(event_grids())
    requested = set(sys.argv[1:])
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(read_event, key, meta, image): key for key, _, meta in events
                if not requested or key in requested}
        for job in as_completed(jobs):
            try:
                job.result()
            except (ee.EEException, OSError) as exc:
                print(jobs[job], type(exc).__name__, str(exc).splitlines()[0][:300], flush=True)


if __name__ == "__main__":
    main()
