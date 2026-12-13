"""Select the fixed India rows whose radar acquisition dates are documented."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = HERE / "data"
sys.path.insert(0, str(WORK / "river_predictor_trial"))
from sample_rivers import ROSTERS

REGIONS = {
    "barak_2022": "Assam", "upper_brahmaputra_2024": "Assam", "tinsukia_2020": "Assam",
    "tripura_2024": "Tripura", "wainganga_2022": "Maharashtra", "panchganga_2021": "Maharashtra",
    "beas_2023": "Punjab", "budameru_2024": "Andhra Pradesh", "pennar_2025": "Andhra Pradesh",
    "ganga_bhagalpur_2024": "Bihar", "buxar_2025": "Bihar", "middle_mahanadi_2022": "Odisha",
    "subarnarekha_2024": "Odisha", "rapti_2022": "Uttar Pradesh", "mathura_2023": "Uttar Pradesh",
    "chaliyar_2019": "Kerala", "ghataprabha_2019": "Karnataka", "laksar_2023": "Uttarakhand",
    "ramnagar_2021": "Uttarakhand", "luni_2017": "Rajasthan", "teesta_2025": "West Bengal",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    frames, events, input_paths = [], [], []
    for file in ROSTERS:
        path = WORK / file
        rows = pd.read_csv(path, usecols=["lon", "lat", "event", "flooded"])
        frames.append(rows)
        input_paths.append(path)
        source = path.parent.parent / "source"
        for event in sorted(set(rows.event) & REGIONS.keys()):
            path = source / f"{event}.json"
            receipt = json.loads(path.read_text())
            assert receipt["dataset"] == "COPERNICUS/S1_GRD" and receipt["radar_day"]
            events.append(dict(event=event, anchor=receipt["radar_day"], source="Sentinel-1 single-date change detection",
                               region=REGIONS[event], lon=receipt["anchor_lon_lat"][0], lat=receipt["anchor_lon_lat"][1],
                               observation=" | ".join(receipt["post_images"])))
            input_paths.append(path)
    all_rows = pd.concat(frames, ignore_index=True)
    assert len(all_rows) == 150_000 and len(events) == len(REGIONS)
    points = all_rows.loc[all_rows.event.isin(REGIONS)].copy()
    points.index.name = "rid"
    points.to_csv(DATA / "india_locations.csv")
    ledger = pd.DataFrame(events)
    ledger.to_csv(DATA / "india_events.csv", index=False)
    paths = {p.relative_to(WORK).as_posix(): digest(p) for p in input_paths}
    (DATA / "india_inputs.json").write_text(json.dumps(paths, indent=2) + "\n")
    print(f"{len(points):,} India rows with dates from {len(ledger)} events in {ledger.region.nunique()} states.")
