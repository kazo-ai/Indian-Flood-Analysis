"""Append high-confidence radar labels when coverage and class counts qualify."""
import json

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from sklearn.neighbors import BallTree

from prepare_round4 import PRIOR_ROSTERS, SAMPLES
from sar_labels import SAR_EVENTS, SOURCE


def prepare_event(event, selection, old, *, events=SAR_EVENTS, source=SOURCE, samples=SAMPLES,
                  sample_cap=2400, anchor=None):
    receipt = source / f"{event}.json"
    if not receipt.exists():
        return dict(event=event, region=events[event][0], selection="no eligible Sentinel-1 source pair")
    meta = json.loads(receipt.read_text())
    data = np.load(source / f"{event}.npz")
    dx, _, x0, _, dy, y0 = meta["transform"]
    lon, lat = anchor or meta["anchor_lon_lat"]
    i, j = int(np.floor((lat - y0) / dy)), int(np.floor((lon - x0) / dx))
    basin = int(data["main_basin"][i, j])
    assert basin > 0 and data["in_india"][i, j] == 1
    region = (data["in_india"] == 1) & (data["main_basin"] == basin) & (data["valid_fraction"] >= .80)
    flooded = region & (data["new_water_fraction"] >= .50)
    dry = region & (data["dry_fraction"] >= .80)
    pixels = distance_transform_edt(~flooded)
    dry &= (pixels >= 5) & (pixels <= 40)
    cells = []
    for mask in (dry, flooded):
        row, col = np.nonzero(mask)
        if len(row):
            coords = np.deg2rad(np.column_stack((y0 + (row + .5) * dy, x0 + (col + .5) * dx)))
            far = old.query(coords, k=1)[0].ravel() * 6371.0088 >= 50
            row, col = row[far], col[far]
        cells.append(np.column_stack((row, col)))
    count = min(sample_cap, *(len(c) for c in cells))
    record = dict(event=event, region=meta["region"], hydrobasins_main_basin=basin,
                  dfo_id="Sentinel-1", catalog_dates=meta["radar_day"],
                  eligible_dry=len(cells[0]), eligible_flood=len(cells[1]))
    if count < 300:
        return dict(**record, selection="fewer than 300 high-confidence cells of one class")
    if selection.loc[selection.selection.eq("selected"), "region"].eq(meta["region"]).any():
        return dict(**record, selection="reach already represented")
    rng = np.random.default_rng(42)
    row, col = np.concatenate([c[rng.choice(len(c), count, replace=False)] for c in cells]).T
    table = pd.DataFrame(dict(lon=x0 + (col + .5) * dx, lat=y0 + (row + .5) * dy,
                              flooded=np.repeat([0, 1], count), event=event, region=meta["region"],
                              hydrobasins_main_basin=basin, source_row=row, source_col=col))
    table = table.sort_values(["source_row", "source_col"]).reset_index(drop=True)
    table.index.name = "rid"
    assert not table.duplicated(["source_row", "source_col"]).any()
    table.to_csv(samples / f"{event}_labels.csv")
    meta.update(dfo_id="Sentinel-1", hydrobasins_main_basin=basin, sample_flood=count, sample_dry=count,
                screening="100 m cells with >=80% usable coverage. Flood >=50% new water. "
                          "Dry >=80% stable land, 0.5–4 km from a flood cell. Both classes separated "
                          "by at least 50 km from all preceding training coordinates.")
    if anchor:
        meta["sampling_anchor_lon_lat"] = anchor
    (samples / f"{event}_labels.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(**record, selection="selected")


if __name__ == "__main__":
    path = SAMPLES / "candidate_selection.csv"
    selection = pd.read_csv(path)
    selection = selection.loc[~selection.event.isin(SAR_EVENTS)]
    frames = [pd.read_csv(file, usecols=["lat", "lon"]) for file in PRIOR_ROSTERS]
    tree = BallTree(np.deg2rad(pd.concat(frames, ignore_index=True)[["lat", "lon"]].to_numpy()), metric="haversine")
    records = [prepare_event(event, selection, tree) for event in SAR_EVENTS]
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    pd.concat([selection, pd.DataFrame(records)], ignore_index=True).to_csv(path, index=False)
