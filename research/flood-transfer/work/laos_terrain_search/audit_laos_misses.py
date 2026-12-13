"""Inspect a stratified sample of Model A's missed Nam Ngum flood points."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from shapely import STRtree, distance

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = HERE / "nam_ngum_error_audit"
SOURCE = WORK / "eight_studies/laos_analysis_rows.csv"
RIVERS = next((WORK / "eight_studies/laos").rglob("Nam_Ngum_river.zip"))
WINDOWS = [("2018-08-03", "2018-09-08"), ("2019-07-25", "2019-09-08"), ("2020-08-05", "2020-10-23")]
CRS = "EPSG:32648"
RADIUS = 45

sys.path.insert(0, str(WORK / "locked_transfer"))
from extract_common import point_values


def prior_predictions():
    points = pd.read_csv(SOURCE)
    points.index.name = "rid"
    pred = pd.read_csv(WORK / "india_def_150k/results/laos_predictions.csv.gz", index_col="rid")
    shared = pd.read_csv(WORK / "laos_shared/sampled/laos.csv", index_col="rid")
    extra = pd.read_csv(WORK / "locked_transfer/sampled/laos.csv", index_col="rid")
    assert points.index.equals(pred.index) and points.flood.equals(pred.flood)
    assert points.index.equals(shared.index) and points.index.equals(extra.index)
    points = points[["East", "North", "flood", "dtr"]].join(pred[["A_score", "A_call"]])
    points = points.join(shared[["elevation", "slope", "distance_to_river", "ndvi", "land_cover"]]).join(extra[["hand"]])
    assert points.A_call.eq(points.A_score.gt(.24)).all()
    samples = gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points.East, points.North), crs=CRS)
    wgs84 = samples.to_crs(4326)
    return samples.assign(lon=wgs84.geometry.x, lat=wgs84.geometry.y)


def select_sample(points):
    missed = points.loc[points.flood.eq(1) & points.A_call.eq(0)]
    driest = points.loc[points.flood.eq(0)]
    assert len(points) == 388 and len(missed) == 59 and len(driest) == 194
    # Sample five slope ranks per river-distance third, breaking ties by row ID.
    subset = []
    for stratum, ids in enumerate(np.array_split(missed.sort_values("distance_to_river", kind="stable").index, 3), 1):
        cells = missed.loc[ids].sort_values("slope", kind="stable")
        positions = np.floor((np.arange(5) + .5) * len(cells) / 5).astype(int)
        subset.append(cells.iloc[positions].assign(river_distance_tertile=stratum))
    wet = pd.concat(subset)
    distances = cdist(wet[["East", "North"]], driest[["East", "North"]])
    i, j = linear_sum_assignment(distances)
    wet = wet.iloc[i].assign(audit_pair=np.arange(1, len(i)+1), role="missed_flood",
                            control_separation_m=distances[i, j])
    dry = driest.iloc[j].assign(audit_pair=wet.audit_pair.to_numpy(), role="inventory_non_flood",
                               control_separation_m=distances[i, j])
    assert len(wet) == len(dry) == 15 and dry.index.is_unique
    return pd.concat([wet, dry])


def river_network():
    with ZipFile(RIVERS) as outer, TemporaryDirectory(prefix="namngum-rivers-") as temporary:
        key = next(name for name in outer.namelist() if name.endswith(".rar"))
        subprocess.run(["tar", "-xf", "-", "-C", temporary], input=outer.read(key), check=True)
        frame = gpd.read_file(Path(temporary) / "la_hye_nn_river1.shp").to_crs(CRS)
    assert len(frame) == 1038 and frame.geometry.is_valid.all()
    return frame


def drainage(points, rivers):
    merit = ee.Image("MERIT/Hydro/v1_0_1").select("upa")
    native = merit.projection()
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation").projection()
    layers = [merit.gte(area).unmask(0).distance(ee.Kernel.euclidean(5000, "meters"))
              .reproject(native).unmask(5000).rename(f"merit_{area}km2_m") for area in (10, 5, 1)]
    surface_water = (ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select(["occurrence", "seasonality"])
                     .unmask(0, sameFootprint=False))
    layers.append(surface_water)
    columns = ["merit_10km2_m", "merit_5km2_m", "merit_1km2_m", "occurrence", "seasonality"]
    measurements = point_values(ee.Image.cat(layers), srtm, columns, points).reindex(points.index)
    np.testing.assert_allclose(measurements.merit_10km2_m, points.distance_to_river, atol=1e-6, rtol=0)
    assert measurements.merit_1km2_m.le(measurements.merit_5km2_m + 1e-8).all()
    nearest = STRtree(rivers.geometry.to_numpy()).nearest(points.geometry.to_numpy())
    measurements["local_river_m"] = distance(points.geometry.to_numpy(), rivers.geometry.iloc[nearest].to_numpy())
    measurements["local_river_gid"] = rivers.gid.iloc[nearest].to_numpy()
    return measurements


def usable_radar(image):
    angle = image.select("angle")
    return image.updateMask(angle.gte(30).And(angle.lte(46))).select(["VV", "VH"])


def radar_audit(points):
    bounds = ee.Geometry.Rectangle([float(points.lon.min() - .03), float(points.lat.min() - .03),
                                    float(points.lon.max() + .03), float(points.lat.max() + .03)])
    pool = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(bounds)
            .filter(ee.Filter.eq("platform_number", "A"))
            .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    geometry = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([x, y], CRS).buffer(RADIUS, 1), {"rid": int(rid)})
                                     for rid, x, y in points[["East", "North"]].itertuples()])
    permanent = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(80)

    def year_review(window):
        start, stop = window
        year = start[:4]
        during = pool.filterDate(start, stop)
        scenes = during.toList(during.size()).map(lambda im: ee.Image(im).toDictionary(
            ["system:index", "system:time_start", "relativeOrbitNumber_start"])).getInfo()
        if not scenes:
            return pd.DataFrame(), []
        metadata = pd.DataFrame(scenes).rename(columns={"system:index": "product", "relativeOrbitNumber_start": "orbit"})
        metadata["date"] = pd.to_datetime(metadata["system:time_start"], utc=True, unit="ms").dt.strftime("%Y-%m-%d")
        outputs, attributes = [], []
        for orbit, products in metadata.groupby("orbit", sort=True):
            track = pool.filter(ee.Filter.eq("relativeOrbitNumber_start", int(orbit)))
            before = track.filterDate(f"{year}-04-01", ee.Date(start).advance(-10, "day"))
            ids = before.aggregate_array("system:time_start").getInfo()
            dates = sorted(set(pd.to_datetime(ids, utc=True, unit="ms").strftime("%Y-%m-%d")))
            if len(dates) < 3:
                continue
            baseline = ee.ImageCollection.fromImages([
                before.filterDate(day, ee.Date(day).advance(1, "day")).map(usable_radar).mosaic() for day in dates])
            base = baseline.median()
            for day, acquisition in products.groupby("date", sort=True):
                current = track.filterDate(day, ee.Date(day).advance(1, "day")).map(usable_radar).mosaic()
                valid = baseline.select("VV").count().gte(3).And(current.select("VV").mask())
                vv_change = current.select("VV").subtract(base.select("VV"))
                vh_change = current.select("VH").subtract(base.select("VH"))
                observed = (valid.And(permanent.Not()).And(base.select("VV").gte(-15))
                            .And(current.select("VV").lte(-16)).And(current.select("VH").lte(-21))
                            .And(vv_change.lte(-3)).And(vh_change.lte(-1.5)))
                tag = f"o{int(orbit)}_{day}"
                outputs.extend([valid.rename(f"{tag}_valid"), observed.rename(f"{tag}_new_water")])
                attributes.append(dict(date=day, orbit=int(orbit), key=tag, products=acquisition['product'].tolist(),
                                       baseline_dates=dates))
        if not outputs:
            return pd.DataFrame(), attributes
        combined = ee.Image.cat(outputs).unmask(0, sameFootprint=False).toFloat()
        reduced = combined.reduceRegions(collection=geometry, reducer=ee.Reducer.mean(), scale=10, crs=CRS, tileScale=4)
        rows = ee.data.computeFeatures({"expression": reduced.map(lambda f: ee.Feature(None, f.toDictionary())),
                                        "pageSize": len(points), "fileFormat": "PANDAS_DATAFRAME"})
        columns = [f"{config['key']}_{field}" for config in attributes for field in ("valid", "new_water")]
        frame = rows.set_index(rows.pop("rid").astype(int))
        assert frame.index.is_unique and set(frame.index) == set(points.index)
        frame = frame.reindex(index=points.index, columns=columns)
        if frame.isna().any().any():
            print(f"{year}: treating {int(frame.isna().sum().sum())} absent raster reductions as unavailable", flush=True)
            frame = frame.fillna(0)
        print(f"{year}: checked {len(attributes)} Sentinel-1 acquisition days", flush=True)
        return frame, attributes

    with ThreadPoolExecutor(max_workers=3) as workers:
        audited = list(workers.map(year_review, WINDOWS))
    acquisitions = [item for _, values in audited for item in values]
    reports = []
    for frame, attributes in audited:
        for config in attributes:
            key = config["key"]
            reports.append(frame[[f"{key}_valid", f"{key}_new_water"]]
                           .set_axis(["valid_fraction", "new_water_fraction"], axis=1)
                           .assign(date=config["date"], orbit=config["orbit"]).rename_axis("rid").reset_index())
    report = pd.concat(reports, ignore_index=True)
    assert not report.duplicated(["rid", "date", "orbit"]).any()
    assert report.valid_fraction.between(0, 1).all() and report.new_water_fraction.between(0, 1).all()
    return report, acquisitions


def main():
    OUT.mkdir(exist_ok=True)
    points = prior_predictions()
    sample = select_sample(points)
    rivers = river_network()
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    with ThreadPoolExecutor(max_workers=2) as workers:
        terrain = workers.submit(drainage, points, rivers)
        water = workers.submit(radar_audit, sample)
        result = points.join(terrain.result()).drop(columns="geometry")
        result["role"] = np.select([result.flood.eq(1) & result.A_call.eq(0), result.flood.eq(1)],
                                    ["missed_flood", "caught_flood"], default="inventory_non_flood")
        result.to_csv(OUT / "all_inventory_drainage.csv")
        print(result.groupby("role")[["slope", "hand", "ndvi", "distance_to_river", "merit_1km2_m", "local_river_m"]]
              .median().to_string(), flush=True)
        radar, acquisitions = water.result()
    sample = sample[["audit_pair", "control_separation_m"]].join(result)
    valid = radar.loc[radar.valid_fraction.ge(.70)]
    best = valid.sort_values(["new_water_fraction", "date"], ascending=[False, True]).drop_duplicates("rid").set_index("rid")
    sample = sample.join(best.add_prefix("best_sar_"))
    sample["satellite_support"] = np.select(
        [sample.best_sar_new_water_fraction.ge(.30), sample.best_sar_new_water_fraction.notna()],
        ["new_water_signal_in_study_window", "no_strong_open_water_signal_on_available_dates"],
        default="insufficient_observations")
    sample.sort_values(["audit_pair", "flood"], ascending=[True, False]).to_csv(OUT / "paired_sample_audit.csv")
    radar.to_csv(OUT / "radar_acquisition_checks.csv", index=False)
    (OUT / "sources.json").write_text(json.dumps(dict(acquisitions=acquisitions, radius_m=RADIUS,
        clear_fraction_required=.70, new_water_fraction_required=.30,
        label_provenance="The published coordinates have binary labels, without point-specific scene dates.",
        selection="Five missed points per original river-distance rank third, evenly spread across slope ranks. Unique non-flood controls minimize overall geographic separation."), indent=2) + "\n")
    print(sample.groupby(["role", "satellite_support"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
