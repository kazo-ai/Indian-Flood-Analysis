"""Search independent Kerala inundation maps for new Model A terrain analogues."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from io import BytesIO
import json
from pathlib import Path
import sys

import ee
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import requests
from scipy.ndimage import distance_transform_edt, label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = HERE / "green_flood_pair_search"
RASTERS = OUT / "official_maps"
WMS = "https://bhuvan-gp1.nrsc.gov.in/bhuvan/wms"
SOUTH = (75.90, 8.75, 77.15, 11.10, 2300, 4300)
NORTH = (75.55, 10.93, 76.55, 12.05, 2400, 2700)
EVENTS = {
    "kerala_2018": (SOUTH, {
        "kl_2018_17_08_15": ("2018-08-17", "ALOS-2 PALSAR-2"),
        "kl_2018_18_08_04": ("2018-08-18", "TerraSAR-X"),
        "kl_2018_18_08_19": ("2018-08-18", "RADARSAT-2"),
        "kl_2018_21_08_06": ("2018-08-21", "RADARSAT-2"),
        "kl_2018_21_08_18": ("2018-08-21", "RADARSAT-2 and Sentinel-1A"),
    }),
    "kerala_2019": (NORTH, {
        "kl_2019_10_08": ("2019-08-10", "Sentinel-1B"),
        "kl_2019_12_08": ("2019-08-12", "RADARSAT-2"),
        "kl_2019_13_08_18": ("2019-08-13", "Sensor not used for independent confirmation"),
    }),
    "kerala_2021": (SOUTH, {
        "kl_2021_16_10_06": ("2021-10-16", "Sentinel-1A"),
        "kl_2021_19_10_06": ("2021-10-19", "Sensor not used for independent confirmation"),
    }),
}
CANOPY = .70
RADAR_DATES = {"kerala_2018": "2018-08-21", "kerala_2019": "2019-08-10", "kerala_2021": "2021-10-16"}
SEPARATE_NRSC = {
    "kerala_2018": {"kl_2018_17_08_15", "kl_2018_18_08_04", "kl_2018_18_08_19", "kl_2018_21_08_06"},
    "kerala_2019": {"kl_2019_12_08"},
    "kerala_2021": set(),
}
MAX_DISTANCE_M = 4000
LIMITS = {"elevation": 40, "slope": 3, "hand": 6, "ndvi": .10}
WET_BLOCK_M = 400

sys.path.insert(0, str(HERE))
from review_krishna import complete_predictors, point_values, points_for_trial, predictors


def download_map(layer, area):
    west, south, east, north, width, height = area
    requests_to_make = {
        "map": dict(request="GetMap", layers=layer, styles="", srs="EPSG:4326",
                    bbox=f"{west},{south},{east},{north}", width=width, height=height, transparent="true"),
        "legend": dict(request="GetLegendGraphic", layer=layer),
    }
    for kind, query in requests_to_make.items():
        path = RASTERS / f"{layer}_{kind}.png"
        if not path.exists():
            response = requests.get(WMS, params=dict(service="WMS", version="1.1.1", format="image/png", **query), timeout=35)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as im:
                im.verify()
            path.write_bytes(response.content)
    with Image.open(RASTERS / f"{layer}_map.png") as map_image:
        values = np.asarray(map_image.convert("RGBA"))
    assert values.shape == (height, width, 4)
    # NRSC marks inundation in cyan and rivers in blue.
    with Image.open(RASTERS / f"{layer}_legend.png") as legend_image:
        legend = np.asarray(legend_image.convert("RGBA"))
    color = np.array([0, 255, 255, 255])
    assert np.all(legend == color, axis=2).any(), layer
    flood = np.all(values == color, axis=2)
    print(layer, int(flood.sum()), "mapped flood cells", flush=True)
    return flood


def projected(lon, lat):
    transform = Transformer.from_crs(4326, 32643, always_xy=True)
    return np.column_stack(transform.transform(np.asarray(lon), np.asarray(lat)))


def raster_candidates(event, area, maps, masks, old):
    west, south, east, north, width, height = area
    dates = list(maps)
    observed = np.stack([masks[name] for name in dates])
    # Keep one representative per 2 × 2 block, prioritizing multi-map agreement.
    total = observed.sum(axis=0)
    regions, _ = label(total > 0, structure=np.ones((3, 3)))
    sizes = np.bincount(regions.ravel())
    flood = (regions > 0) & (sizes[regions] >= 3)
    row, col = np.nonzero(flood)
    order = np.argsort(-total[row, col], kind="stable")
    blocks = (row // 2) * ((width + 1) // 2) + col // 2
    _, first = np.unique(blocks[order], return_index=True)
    keep = order[first]
    row, col = row[keep], col[keep]
    lon = west + (col + .5) * (east - west) / width
    lat = north - (row + .5) * (north - south) / height
    locations = pd.DataFrame(dict(lon=lon, lat=lat, row=row, col=col, event=event,
                                  nrsc_map_count=total[row, col]))
    for key in dates:
        locations[key] = masks[key][row, col]
    nearest = old.query(projected(lon, lat))[0] if len(lon) else np.array([])
    return locations.loc[nearest >= 30].reset_index(drop=True)


def static_terrain():
    base, projection = predictors()
    hand = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").rename("hand")
    country = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "India"))
    india = ee.Image(0).byte().paint(country, 1).rename("india")
    columns = ["elevation", "slope", "ndvi", "soil_texture", "hand", "india"]
    return base.addBands([hand, india]).select(columns), projection, columns


def sample_blocks(points, image, projection, columns, workers=4):
    if points.empty:
        return pd.DataFrame(columns=columns, index=points.index)
    batches = [points.iloc[loc:loc+1300] for loc in range(0, len(points), 1300)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(point_values, image, projection, columns, part) for part in batches]
        sampled = pd.concat([future.result() for future in futures]).reindex(points.index)
    return sampled


def maps_and_terrain():
    RASTERS.mkdir(parents=True, exist_ok=True)
    points = points_for_trial("india")
    assert len(points) == 150_000
    old = cKDTree(projected(points.lon, points.lat))
    with ThreadPoolExecutor(max_workers=5) as pool:
        acquisitions = {name: pool.submit(download_map, name, area)
                        for area, dates in EVENTS.values() for name in dates}
        masks = {}
        for name, task in acquisitions.items():
            try:
                masks[name] = task.result()
            except (requests.RequestException, OSError) as error:
                print(f"{name} unavailable: {error}", flush=True)
    static, projection, columns = static_terrain()
    records, survivors = [], []
    used = {}
    for event in ("kerala_2019", "kerala_2018", "kerala_2021"):
        area, maps = EVENTS[event]
        maps = {key: meta for key, meta in maps.items() if key in masks}
        if not maps:
            continue
        used[event] = [area, maps]
        frame = raster_candidates(event, area, maps, masks, old).rename_axis("rid")
        print(event, f"sampling terrain at {len(frame):,} mapped cells", flush=True)
        base_path = OUT / f"{event}_terrain_candidates.csv"
        X = sample_blocks(frame, static, projection, columns, workers=6)
        plants = X.slope.ge(4) & X.hand.ge(5) & X.ndvi.ge(CANOPY) & X.india.eq(1)
        chosen = frame.join(X).loc[plants].copy()
        chosen["initial_cell_rid"] = chosen.index
        chosen["nrsc_layers"] = chosen[list(maps)].apply(lambda v: ";".join(v.index[v.to_numpy(dtype=bool)]), axis=1)
        chosen["nrsc_days"] = chosen.nrsc_layers.map(lambda keys: ";".join(sorted({maps[k][0] for k in keys.split(";")})))
        records.append(dict(event=event, map_cells_screened=len(frame), terrain_matches=len(chosen),
                            terrain_matches_soil_available=int(chosen.soil_texture.notna().sum())))
        survivors.append(chosen.drop(columns=list(maps)))
        survivors[-1].to_csv(base_path, index=False)
        print(event, int(plants.sum()), "terrain and vegetation matches", flush=True)
    pool = pd.concat(survivors, ignore_index=True).rename_axis("rid")
    pool.to_csv(OUT / "candidate_pool.csv")
    pd.DataFrame(records).to_csv(OUT / "search_counts.csv", index=False)
    (OUT / "map_provenance.json").write_text(json.dumps(used, indent=2) + "\n")


def buffered_means(points, image, columns):
    geometry = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]).buffer(25, 1), {"rid": int(rid)})
        for rid, lon, lat in points[["lon", "lat"]].itertuples()
    ])
    reduced = image.unmask(0, sameFootprint=False).reduceRegions(
        collection=geometry, reducer=ee.Reducer.mean(), scale=10, crs="EPSG:32643", tileScale=4)
    raw = ee.data.computeFeatures({"expression": reduced.map(lambda f: ee.Feature(None, f.toDictionary())),
                                   "pageSize": len(points), "fileFormat": "PANDAS_DATAFRAME"})
    table = raw.set_index(raw.pop("rid").astype(int))
    assert table.index.is_unique and set(table.index) == set(points.index)
    return table.reindex(index=points.index, columns=columns).fillna(0)


def bounds_for(points, pad=.06):
    return ee.Geometry.Rectangle([float(points.lon.min() - pad), float(points.lat.min() - pad),
                                  float(points.lon.max() + pad), float(points.lat.max() + pad)])


def masked_sar(image):
    angle = image.select("angle")
    return image.updateMask(angle.gte(30).And(angle.lte(46))).select(["VV", "VH"])


def radar_event(event, points):
    target = date.fromisoformat(RADAR_DATES[event])
    asset = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(bounds_for(points))
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    during = asset.filterDate(target.isoformat(), (target + timedelta(days=1)).isoformat())
    orbits = sorted(set(during.aggregate_array("relativeOrbitNumber_start").getInfo()))
    history = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0, sameFootprint=False)
    bands, columns, sources = [], [], []
    for orbit in orbits:
        same = asset.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
        pre = same.filterDate((target - timedelta(days=100)).isoformat(), (target - timedelta(days=12)).isoformat())
        times = pre.aggregate_array("system:time_start").getInfo()
        days = sorted(set(pd.to_datetime(times, utc=True, unit="ms").strftime("%Y-%m-%d")))
        if len(days) < 3:
            continue
        previous = ee.ImageCollection.fromImages([
            pre.filterDate(day, ee.Date(day).advance(1, "day")).map(masked_sar).mosaic() for day in days])
        scene = during.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
        current = scene.map(masked_sar).mosaic()
        baseline = previous.median()
        vv, vh = current.select("VV"), current.select("VH")
        bvv, bvh = baseline.select("VV"), baseline.select("VH")
        clear = previous.select("VV").count().gte(3).And(vv.mask())
        wet = (clear.And(history.lt(80)).And(bvv.gte(-15)).And(vv.lte(-16)).And(vh.lte(-21))
               .And(vv.subtract(bvv).lte(-3)).And(vh.subtract(bvh).lte(-1.5)))
        dry = clear.And(history.lt(50)).And(vv.gte(-14)).And(bvv.gte(-15)).And(vv.subtract(bvv).gte(-1))
        names = [f"o{orbit}_{suffix}" for suffix in ("clear", "new_water", "stable_dry")]
        bands.append(ee.Image.cat([clear, wet, dry]).rename(names))
        columns.extend(names)
        sources.append(dict(orbit=orbit, day=target.isoformat(), baseline_days=days,
                            scene_ids=scene.aggregate_array("system:index").getInfo()))
    return (ee.Image.cat(bands) if bands else None), columns, sources


def summarize_sar(points, image, columns, sources):
    if not sources or points.empty:
        return pd.DataFrame(dict(sar_clear=0., sar_new_water=0., sar_stable_dry=0.), index=points.index)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(buffered_means, points.iloc[i:i+170], image, columns) for i in range(0, len(points), 170)]
        raw = pd.concat([task.result() for task in jobs]).reindex(points.index)
    for acquisition in sources:
        orbit = acquisition["orbit"]
        valid = raw[f"o{orbit}_clear"].ge(.70)
        for field in ("new_water", "stable_dry"):
            raw.loc[~valid, f"o{orbit}_{field}"] = 0.
    return raw.assign(sar_clear=raw.filter(regex="_clear$").max(axis=1),
                      sar_new_water=raw.filter(regex="_new_water$").max(axis=1),
                      sar_stable_dry=raw.filter(regex="_stable_dry$").max(axis=1))


def water_history(event, points):
    target = date.fromisoformat(RADAR_DATES[event])
    historical = (ee.ImageCollection("JRC/GSW1_4/MonthlyHistory").filter(ee.Filter.eq("month", target.month))
                  .filterDate("1984-01-01", f"{target.year}-01-01").select("water"))
    counts = historical.map(lambda image: image.eq(2).rename("wet").addBands(image.gt(0).rename("seen"))).sum()
    observed = counts.select("seen")
    eligible = observed.gte(3)
    wet = counts.select("wet")
    recurrence = eligible.And(wet.gte(2)).And(wet.divide(observed.max(1)).gte(.20))
    permanent = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(80)
    columns = ["history_covered_area", "recurring_or_permanent_area"]
    image = eligible.addBands(recurrence.Or(permanent)).rename(columns)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(buffered_means, points.iloc[i:i+200], image, columns) for i in range(0, len(points), 200)]
        return pd.concat([job.result() for job in jobs]).reindex(points.index)


def a_features(points):
    if len(points) <= 1000:
        return complete_predictors(points)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = [points.iloc[i:i+1000] for i in range(0, len(points), 1000)]
        return pd.concat(list(pool.map(complete_predictors, parts)))


def verified_flood(event, candidates, image, columns, sources):
    X = a_features(candidates)
    wet = candidates.drop(columns=["elevation", "slope", "hand", "ndvi", "soil_texture"]).join(X)
    wet["all_predictors"] = wet[X.columns].notna().all(axis=1)
    radar = summarize_sar(wet, image, columns, sources)
    wet = wet.join(radar).join(water_history(event, wet))
    companions = wet.nrsc_layers.map(lambda value: len(set(value.split(";")) & SEPARATE_NRSC[event]))
    two_maps = (wet.nrsc_layers.str.contains("kl_2019_10_08") & wet.nrsc_layers.str.contains("kl_2019_12_08"))
    if event == "kerala_2018":
        distinct_days = wet.nrsc_layers.map(lambda value: len({EVENTS[event][1][layer][0]
            for layer in value.split(";") if layer in SEPARATE_NRSC[event]}))
        two_maps |= distinct_days.ge(2)
    independent_sar = companions.ge(1) & wet.sar_new_water.ge(.30)
    wet["two_independent_official_dates"] = two_maps
    wet["official_plus_independent_sar"] = independent_sar
    wet["verified_flood"] = ((two_maps | independent_sar) & wet.history_covered_area.ge(.50)
                             & wet.recurring_or_permanent_area.le(.10)
                             & wet.all_predictors & wet.slope.ge(4) & wet.hand.ge(5) & wet.ndvi.ge(CANOPY))
    return wet


def dry_nearby(wet, event, nrsc_layers, original):
    west, south, east, north, width, height = EVENTS[event][0]
    dx, dy = (east - west) / width, (north - south) / height
    mapped = np.zeros((height, width), dtype=bool)
    for name in nrsc_layers:
        with Image.open(RASTERS / f"{name}_map.png") as im:
            rgba = np.asarray(im.convert("RGBA"))
        mapped |= np.all(rgba == [0, 255, 255, 255], axis=2)
    row0, row1 = max(0, int(wet.row.min()) - 85), min(height, int(wet.row.max()) + 86)
    col0, col1 = max(0, int(wet.col.min()) - 85), min(width, int(wet.col.max()) + 86)
    distance = distance_transform_edt(~mapped[row0:row1, col0:col1], sampling=(dy*110_600, dx*109_400))
    row, col = np.nonzero(distance >= 150)
    row, col = row+row0, col+col0
    lattice = (row % 3 == 0) & (col % 3 == 0)
    row, col = row[lattice], col[lattice]
    frame = pd.DataFrame(dict(row=row, col=col, lon=west+(col+.5)*dx, lat=north-(row+.5)*dy))
    coords = projected(frame.lon, frame.lat)
    within = cKDTree(projected(wet.lon, wet.lat)).query(coords)[0]
    distinct = original.query(coords)[0] >= 30
    keep = distinct & (within >= 150) & (within <= MAX_DISTANCE_M)
    near = frame.loc[keep].copy()
    # Sample dry controls by distance band and spatial block.
    near["distance_from_wet_m"] = within[keep]
    near["distance_band"] = np.floor(near.distance_from_wet_m / 500).astype(int)
    near["control_block"] = (near.row // 35) * width + near.col // 35
    return (near.sort_values(["distance_from_wet_m", "row", "col"])
            .groupby(["control_block", "distance_band"], sort=False).head(12).rename_axis("rid"))


def match_cost(wet, dry):
    left, right = projected(wet.lon, wet.lat), projected(dry.lon, dry.lat)
    separation = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    available = (separation >= 150) & (separation <= MAX_DISTANCE_M)
    cost = separation / MAX_DISTANCE_M
    for name, limit in LIMITS.items():
        difference = np.abs(wet[name].to_numpy()[:, None] - dry[name].to_numpy()[None, :])
        available &= difference <= limit
        cost += difference / limit
    return separation, np.where(available, cost, np.inf)


def verified_pairs(event, evidence, image, columns, sources, maps, original):
    wet = evidence.loc[evidence.verified_flood].copy()
    if wet.empty or not sources:
        return pd.DataFrame(), dict(nearby_dry=0, terrain_compatible_dry=0, verified_dry=0)
    near = dry_nearby(wet, event, maps, original)
    static, projection, names = static_terrain()
    rough = sample_blocks(near, static, projection, names)
    near = near.join(rough)
    near = near.loc[near.india.eq(1) & near.ndvi.ge(.65) & near.soil_texture.notna()]
    _, cost = match_cost(wet, near)
    dry = near.loc[np.isfinite(cost).any(axis=0)].copy()
    print(event, f"{len(wet)} verified wet candidates and {len(dry)} compatible dry candidates", flush=True)
    counts = dict(nearby_dry=len(rough), terrain_compatible_dry=len(dry), verified_dry=0)
    if dry.empty:
        return pd.DataFrame(), counts
    radar = summarize_sar(dry, image, columns, sources)
    dry = dry.join(radar)
    dry = dry.loc[dry.sar_stable_dry.ge(.70) & dry.sar_new_water.lt(.05)]
    if dry.empty:
        return pd.DataFrame(), counts
    fields = a_features(dry)
    dry = dry.drop(columns=["elevation", "slope", "hand", "ndvi", "soil_texture"]).join(fields, how="inner")
    counts["verified_dry"] = len(dry)
    distances, cost = match_cost(wet, dry)
    left, right = linear_sum_assignment(np.hstack([cost, np.full((len(wet), len(wet)), 1000.)]))
    matched = right < len(dry)
    i, j = left[matched], right[matched]
    wet = wet.iloc[i].assign(pair=np.arange(1, len(i)+1), flooded=1,
                            pair_distance_m=distances[i, j], verification="independent flood observations")
    dry = dry.iloc[j].assign(pair=wet.pair.to_numpy(), flooded=0, event=event,
                            pair_distance_m=distances[i, j], verification="stable dry SAR and outside mapped inundation")
    pair = pd.concat([wet, dry], ignore_index=True).sort_values(["pair", "flooded"], ascending=[True, False])
    return pair, counts


def spatial_representatives(points):
    frame = points.copy()
    coords = np.floor(projected(frame.lon, frame.lat) / WET_BLOCK_M).astype(int)
    frame["block_e"], frame["block_n"] = coords[:, 0], coords[:, 1]
    return (frame.sort_values(["nrsc_map_count", "ndvi"], ascending=False, kind="stable")
            .drop_duplicates(["block_e", "block_n"]).sort_index())


def review_and_match():
    pool = pd.read_csv(OUT / "candidate_pool.csv", index_col="rid")
    maps = json.loads((OUT / "map_provenance.json").read_text())
    candidates = pool.loc[pool.soil_texture.notna()]
    baseline = points_for_trial("india")
    original = cKDTree(projected(baseline.lon, baseline.lat))
    events, evidence, pairs = [], [], []
    for event, all_candidates in candidates.groupby("event", sort=True):
        subset = spatial_representatives(all_candidates)
        print(event, f"reviewing {len(subset)} spatial representatives from {len(all_candidates)} candidates", flush=True)
        image, features, scenes = radar_event(event, subset)
        wet = verified_flood(event, subset, image, features, scenes)
        evidence.append(wet)
        print(event, f"{len(wet)} usable-feature candidates screened; {wet.verified_flood.sum()} verified", flush=True)
        matches, counts = verified_pairs(event, wet, image, features, scenes, maps[event][1], original)
        pairs.append(matches)
        events.append(dict(event=event, candidates=len(all_candidates), reviewed=len(wet), full_A_predictors=int(wet.all_predictors.sum()),
                           historical_recurrence_exclusions=int(wet.recurring_or_permanent_area.gt(.10).sum()),
                           two_acquisitions=int(wet.verified_flood.sum()), pairs=len(matches)//2,
                           radar_scenes=scenes, **counts))
    if evidence:
        pd.concat(evidence).to_csv(OUT / "candidate_label_audit.csv")
    final = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame()
    if not final.empty:
        assert final.groupby(["event", "pair"]).flooded.agg(lambda ys: sorted(ys) == [0, 1]).all()
        assert not final.duplicated(["lon", "lat"]).any()
        assert (original.query(projected(final.lon, final.lat))[0] >= 30).all()
        assert len(final) % 2 == 0
    final.to_csv(OUT / "matched_india_green_flood_pairs.csv", index=False)
    summary = dict(candidates=len(pool), complete_soil_candidates=len(candidates), verified=sum(e["two_acquisitions"] for e in events),
                   pairs=len(final)//2, events=events, dry_limits=LIMITS, dry_maximum_distance_m=MAX_DISTANCE_M,
                   wet_representative_grid_m=WET_BLOCK_M)
    (OUT / "pair_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    if sys.argv[1:] == ["review"]:
        review_and_match()
    else:
        maps_and_terrain()
