"""Join the nearest HydroRIVERS reach and GCN250 to each frozen point roster."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from fit import HERE, NEW, SAMPLES, digest
from locations import SITES, locations
from sample_rivers import coordinate_digest, save_csv

ARCHIVES = {
    "as": ("india", "laos", "yangon", "yeoju", "sylhet", "yom", "busan", "demak", "oman"),
    "af": ("shebelle", "oman"),
    "au": ("demak",),
    "eu": ("england", "italy", "oman"),
    "sa": ("sao_paulo",),
}


def river_subset(points, path):
    bounds = (points.lon.min() - 1, points.lat.min() - 1, points.lon.max() + 1, points.lat.max() + 1)
    info = pyogrio.read_info(path)
    assert info["crs"] == "EPSG:4326"
    if not shapely.intersects(shapely.box(*bounds), shapely.box(*info["total_bounds"])):
        return None
    subset = pyogrio.read_dataframe(path, columns=["HYRIV_ID", "ORD_STRA"], bbox=bounds, use_arrow=True)
    if not subset.empty:
        return subset


def nearest(points, rivers):
    # Measure point-to-river distances in local UTM zones.
    zones = np.floor((points.lon + 180) / 6).astype(int) + 1
    codes = zones + np.where(points.lat < 0, 32700, 32600)
    parts = []
    for code, group in points.groupby(codes):
        west, south = group.min()
        east, north = group.max()
        ids = rivers.sindex.query(shapely.box(west - 1, south - 1, east + 1, north + 1))
        nearby = rivers.iloc[ids].to_crs(epsg=int(code))
        coords = gpd.GeoSeries(gpd.points_from_xy(group.lon, group.lat), crs=4326).to_crs(epsg=int(code))
        tree = shapely.STRtree(nearby.geometry.values)
        (point_index, reach_index), distance = tree.query_nearest(coords.values, return_distance=True)
        orders = nearby.ORD_STRA.to_numpy(dtype=int)[reach_index]
        reach_id = nearby.HYRIV_ID.to_numpy(dtype=int)[reach_index]
        # Prefer the larger stream at a tied confluence, then the lower ID.
        order = np.lexsort((reach_id, -orders, distance, point_index))
        chosen = order[np.r_[True, np.diff(point_index[order]) != 0]]
        assert np.array_equal(point_index[chosen], np.arange(len(group)))
        assert distance.max() < 50_000
        for i in np.linspace(0, len(group) - 1, min(6, len(group)), dtype=int):
            direct = shapely.distance(coords.iloc[i], nearby.geometry.values)
            assert abs(direct.min() - distance[chosen[i]]) < 1e-6
        parts.append(pd.DataFrame({"stream_order": orders[chosen], "river_id": reach_id[chosen],
                                   "distance_m": distance[chosen]}, index=group.index))
    result = pd.concat(parts).sort_index()
    assert result.index.equals(points.index) and result.stream_order.between(1, 12).all()
    result.index.name = "rid"
    return result


def run(sites):
    coords = {site: locations(site) for site in sites}
    layers = {site: [] for site in sites}
    hashes = {}
    for region, coverage in ARCHIVES.items():
        needed = [s for s in sites if s in coverage]
        if not needed:
            continue
        archive = HERE / "source" / f"rivers_{region}.zip"
        hashes[region] = digest(archive)
        with TemporaryDirectory(dir=HERE / "source") as directory, ZipFile(archive) as z:
            for member in z.namelist():
                if Path(member).suffix.lower() in {".dbf", ".shx", ".prj", ".shp", ".sbn", ".sbx"}:
                    z.extract(member, directory)
            path, = Path(directory).rglob("*.shp")
            for site in needed:
                frame = river_subset(coords[site], path)
                if frame is not None:
                    print(site, region, "reaches:", len(frame), flush=True)
                    layers[site].append(frame)
    for site in sites:
        points = coords[site]
        rivers = pd.concat(layers[site], ignore_index=True).drop_duplicates("HYRIV_ID")
        match = nearest(points, rivers)
        save_csv(match, HERE / "source" / f"{site}_matches.csv")
        curve = HERE / "curve" / f"{site}.csv"
        receipt = json.loads(curve.with_suffix(".json").read_text())
        assert digest(curve) == receipt["feature_sha256"]
        assert coordinate_digest(points) == receipt["coordinate_sha256"]
        cn = pd.read_csv(curve, index_col="rid")
        assert cn.index.equals(match.index)
        data = match[["stream_order"]].join(cn)
        assert list(data) == NEW and data.curve_number.dropna().between(1, 100).all()
        path = SAMPLES / f"{site}.csv"
        save_csv(data, path)
        meta = dict(rows=len(data), columns=NEW, coordinate_sha256=coordinate_digest(points),
                    feature_sha256=digest(path), curve_source=receipt, missing=data.isna().sum().to_dict(),
                    river_archives={r: h for r, h in hashes.items() if site in ARCHIVES[r]},
                    stream_definition="Nearest HydroRIVERS v1.0 line in local UTM, ORD_STRA",
                    river_distance_max_m=match.distance_m.max(), orders=match.stream_order.value_counts().to_dict())
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(site, len(data), "max distance m", round(match.distance_m.max()), "missing", meta["missing"],
              "orders", sorted(meta["orders"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("india", "test"))
    run(["india"] if parser.parse_args().group == "india" else list(SITES))
