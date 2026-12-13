"""Join previous three days of rainfall and modeled river flow to each event."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import json
import sys
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import ee
import numpy as np
import pandas as pd
from shapely.affinity import scale
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = HERE / "data"
FLOWS = HERE / "source" / "daily_flow"
API = "https://geoglows.ecmwf.int/api/v2"
NETWORK = "https://livefeeds3.arcgis.com/arcgis/rest/services/GEOGLOWS/GlobalWaterModel_Medium/MapServer/0/query"
FLOW = "preceding_flow_relative_to_q95"
sys.path.insert(0, str(WORK))
from recent_rainfall.sample import BAND, DATASET, FEATURE, sample_window
from prepare_india import digest


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "India-Yangon flood transfer research"}), timeout=55) as source:
                return source.read()
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def snap_to_drainage(lon, lat):
    step = 0.0008333333333333334
    center_x = np.floor(lon / step) * step + step / 2
    center_y = np.floor(lat / step) * step + step / 2
    half = 64
    cols, rows = np.meshgrid(np.arange(-half, half+1), np.arange(-half, half+1))
    lon_cells = center_x + cols * step
    lat_cells = center_y - rows * step
    dx = (lon_cells - lon) * 111.195 * np.cos(np.deg2rad(lat))
    dy = (lat_cells - lat) * 111.195
    distance = np.hypot(dx, dy)
    grid = {"crsCode": "EPSG:4326", "dimensions": {"width": 2*half+1, "height": 2*half+1},
            "affineTransform": {"scaleX": step, "shearX": 0, "translateX": center_x - (half+.5)*step,
                                "scaleY": -step, "shearY": 0, "translateY": center_y + (half+.5)*step}}
    upa = ee.Image("MERIT/Hydro/v1_0_1").select("upa").unmask(0, False)
    upstream = ee.data.computePixels({"expression": upa, "grid": grid, "fileFormat": "NUMPY_NDARRAY"})["upa"]
    in_range = distance <= 5
    maximum = upstream[in_range].max()
    ranked = np.where(in_range & (upstream == maximum), distance, np.inf)
    cell = np.unravel_index(ranked.argmin(), ranked.shape)
    return dict(lon=float(lon_cells[cell]), lat=float(lat_cells[cell]), anchor_distance_km=float(distance[cell]),
                upstream_area_km2=float(upstream[cell]))


def match_reach(lon, lat):
    longitudinal_scale = 111.195 * np.cos(np.deg2rad(lat))
    dx, dy = 5 / longitudinal_scale, 5 / 111.195
    params = dict(f="geojson", where="1=1", geometry=f"{lon-dx},{lat-dy},{lon+dx},{lat+dy}",
                  geometryType="esriGeometryEnvelope", inSR=4326, outSR=4326, returnGeometry="true",
                  outFields="comid,upstreamarea,streamorder", resultRecordCount=1000)
    payload = json.loads(fetch(f"{NETWORK}?{urlencode(params)}"))
    if "error" in payload:
        raise ValueError(payload["error"])
    nearby = []
    center = Point(lon, lat)
    for entry in payload["features"]:
        fields = entry["properties"]
        line = shape(entry["geometry"])
        distance = scale(line, xfact=longitudinal_scale, yfact=111.195, origin=(lon, lat)).distance(center)
        if distance <= 5 and fields["upstreamarea"]:
            nearby.append((fields["upstreamarea"], -distance, int(fields["comid"]), fields["streamorder"]))
    if nearby:
        area, distance, reach, order = max(nearby)
        return reach, dict(lon=lon, lat=lat, anchor_distance_km=-distance, upstream_area_km2=area/1_000_000,
                           stream_order=order, reach_match="largest GEOGLOWS upstream area within 5 km")

    snapped = snap_to_drainage(lon, lat)
    query = urlencode(dict(lon=f"{snapped['lon']:.6f}", lat=f"{snapped['lat']:.6f}"))
    reach = int(json.loads(fetch(f"{API}/getriverid?{query}"))["river_id"])
    return reach, dict(**snapped, reach_match="nearest GEOGLOWS reach to largest MERIT drainage area within 5 km")


def recover_flow(event):
    reach, snapped = match_reach(event.lon, event.lat)
    path = FLOWS / f"{reach}.csv"
    url = f"{API}/retrospectivedaily/{reach}?format=csv"
    if not path.exists():
        temporary = FLOWS / f"{reach}_{event.event}.tmp"
        temporary.write_bytes(fetch(url))
        temporary.replace(path)
    daily = pd.read_csv(path)
    dates = pd.to_datetime(daily.time, utc=True).dt.tz_localize(None).dt.normalize()
    assert dates.is_unique and str(reach) in daily.columns
    flow = pd.Series(daily[str(reach)].to_numpy(float), index=dates).sort_index()
    assert flow.dropna().ge(0).all()
    expected = pd.date_range(end=pd.Timestamp(date.fromisoformat(event.anchor)) - pd.Timedelta(days=1), periods=3)
    matched = flow.reindex(expected)
    climate = flow.loc["1981":"2010"]
    q95 = float(climate.quantile(.95))
    assert matched.notna().all() and climate.count() > 10000 and q95 > 0
    daily_max = float(matched.max())
    print(f"{event.event}: river {reach}, 3-day max {daily_max:.2f} m³/s, reference Q95 {q95:.2f}", flush=True)
    return dict(event=event.event, geoglows_river_id=reach, **snapped, historical_q95_m3s=q95,
                preceding_daily_max_m3s=daily_max, **{FLOW: float(np.log1p(daily_max/q95))},
                flow_source=url, flow_source_sha256=digest(path),
                flow_days=" / ".join(d.date().isoformat() for d in expected),
                daily_flows_m3s=" / ".join(f"{value:.5g}" for value in matched))


def main(site, reuse_rain):
    roster = DATA / f"{site}_locations.csv"
    event_file = DATA / f"{site}_events.csv"
    points = pd.read_csv(roster, index_col="rid")
    ledger = pd.read_csv(event_file)
    assert set(points.event) == set(ledger.event) and ledger.event.is_unique
    output = DATA / f"{site}_dynamic.csv"
    receipt = DATA / f"{site}_dynamic.json"
    if reuse_rain:
        prior = json.loads(receipt.read_text())
        assert prior["feature_sha256"] == digest(output) and prior["sampling_roster_sha256"] == digest(roster)
        assert prior["event_ledger_sha256"] == digest(event_file)
        rows = pd.read_csv(output, index_col="rid", usecols=["rid", "event", "anchor", FEATURE],
                           float_precision="round_trip")
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(150_000)
    collection = ee.ImageCollection(DATASET).select(BAND)
    native = collection.first().projection().getInfo()
    FLOWS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        flows = [pool.submit(recover_flow, event) for event in ledger.itertuples(index=False)]
        anchors = ledger.set_index("event").anchor.to_dict()
        rain = [] if reuse_rain else [pool.submit(sample_window, name, subset, anchors[name], collection, native)
                                     for name, subset in points.groupby("event")]
        river_receipts = pd.DataFrame([task.result() for task in flows])
        rainfall = [task.result() for task in rain]
    if not reuse_rain:
        rows = pd.concat([data for data, _ in rainfall]).sort_index()
    assert rows.index.equals(points.index)
    rows[FLOW] = rows.event.map(river_receipts.set_index("event")[FLOW])
    assert rows[FLOW].notna().all()
    rows.to_csv(output)
    river_receipts.to_csv(DATA / f"{site}_river_flow.csv", index=False)
    manifest = dict(era5_land=DATASET, flow_api=API, flow_reference_years="1981–2010", river_network=NETWORK,
                    sampling_roster_sha256=digest(roster), event_ledger_sha256=digest(event_file),
                    feature_sha256=digest(output),
                    rainfall=prior["rainfall"] if reuse_rain else [metadata for _, metadata in rainfall])
    receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{site}: {len(rows):,} dated rows with {rows[FEATURE].isna().sum()} missing rainfall values.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=["india", "yangon"])
    parser.add_argument("--reuse-rain", action="store_true")
    args = parser.parse_args()
    main(args.site, args.reuse_rain)
