"""Retrieve same-event radar grids and urban context used to screen new samples."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import ee
import numpy as np

from cohorts import EVENTS, PEAK_DAYS, PREVIOUS, PROJECT, SOURCE

sys.path.insert(0, str(PREVIOUS))
from urban_labels import LAND, S2, OPTICAL, grid_for, read_grid, urban_context, radar_labels, basin_background


def radar(event, background, selected=None):
    name, box, start, end = EVENTS[event]
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    key = event if selected is None else event + "_second"
    peak = PEAK_DAYS[event] if selected is None else selected[0]
    if selected is not None:
        start, end = selected
    radar_labels(key, (name, peak, box, center), background, directory=SOURCE,
                 window=(start, end), nominal_scale_m=60)
    receipt = SOURCE / f"{key}.json"
    if not receipt.exists():
        return
    meta = json.loads(receipt.read_text())
    dx, _, _, _, dy, _ = meta["transform"]
    _, grid = grid_for(box, [dx, 0, -180, 0, dy, 90])
    image = urban_context().select(LAND).toFloat().unmask(0, False)
    data = read_grid(image, grid, LAND)
    np.savez_compressed(SOURCE / f"{key}_land.npz", **{k: data[k] for k in LAND})


if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    ee.data.setDeadline(180_000)
    borders = basin_background()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(radar, key, borders) for key in PEAK_DAYS]
        jobs.append(pool.submit(radar, "patna_2019_checked", borders, ("2019-10-02", "2019-10-04")))
        for job in jobs:
            job.result()
