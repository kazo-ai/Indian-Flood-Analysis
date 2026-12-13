"""Sample reference flood footprints and nearby land from public vector inventories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
from zipfile import ZipFile

import ee
import geopandas as gpd
import numpy as np
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from shapely import make_valid
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform as convert

from run_external import POINTS, SOURCE, WORK, digest, sample_labels

sys.path.insert(0, str(WORK / "india_basin_expansion"))
from download_labels import grid_for

STEP = 0.0008983152841195216


def land_mask(grid):
    cover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    valid_land = cover.neq(80).And(water.lt(80)).unmask(0, False).rename("land").toByte()
    result = ee.data.computePixels({"expression": valid_land, "grid": grid, "bandIds": ["land"],
                                    "fileFormat": "NUMPY_NDARRAY"})
    return result["land"] == 1


def map_grid(site, geometries, domain, provenance, exclusions=()):
    transform, request = grid_for(domain.bounds, [STEP, 0, -180, 0, -STEP, 90])
    affine = Affine(*transform)
    dimensions = request["dimensions"]
    dims = (dimensions["height"], dimensions["width"])

    def mask(features):
        safe = [make_valid(item) for item in features if item is not None and not item.is_empty]
        assert safe, site
        return geometry_mask(safe, dims, affine, invert=True)

    observed_area = mask([domain])
    flood = mask(geometries) & observed_area
    dry = observed_area & ~flood
    if len(exclusions):
        dry &= ~mask(exclusions)
    eligible = observed_area & land_mask(request)
    raster = SOURCE / f"{site}_reference_grid.npz"
    np.savez_compressed(raster, flood=flood, dry=dry, eligible=eligible)
    sample_labels(site, flood, dry, transform,
                  dict(provenance, grid_sha256=digest(raster), grid_file=raster.name, nominal_scale_m=100,
                       label_rule="Cell centers inside observed flood footprints. Nearby land outside the mapped footprints supplies background controls. Permanent water is masked."),
                  eligible)


def england():
    source = SOURCE / "england_severn.meta"
    records = json.loads(source.read_text())["features"]
    def july(row):
        props = row["properties"]
        return ((props.get("start_date") or "").startswith("2007-07")
                and props.get("fluvial_f") in (True, "True"))

    floods = [shape(feat["geometry"]) for feat in records if july(feat)]
    assert len(floods) >= 20
    domain = box(-2.56, 51.77, -2.05, 52.31)
    map_grid("england", floods, domain, dict(reference="Lower Severn, July 2007", observation_date="2007-07",
             dataset="Environment Agency Recorded Flood Outlines", source_file=source.name, source_sha256=digest(source),
             notes="New Lower Severn sample from the flood atlas used by the England paper. Nearby outside-footprint controls."))


def busan():
    source = SOURCE / "busan_geometries.meta"
    records = json.loads(source.read_text())["features"]
    floods, excluded = [], []
    for feat in records:
        prop = feat["properties"]
        if prop.get("stdg_ctpv_cd") != 26:
            continue
        cause = prop.get("fldn_cs_dtl_nm") or ""
        geometry = shape(feat["geometry"])
        if any(word in cause for word in ("월파", "해일", "해수", "해수욕장")):
            excluded.append(geometry)
        else:
            floods.append(geometry)
    assert 400 < len(floods) < 2000
    domain = box(128.77, 35, 129.30, 35.39)
    map_grid("busan", floods, domain, dict(reference="Busan flood traces, 2002–2022 archive", observation_date="2002–2022",
             dataset="Korea MOIS Flood Trace Map via Esri Korea", source_file=source.name, source_sha256=digest(source),
             notes="Same public historical polygon source and date range as the Busan paper. Reconstructed, class-balanced sample; documented seawater and surge causes excluded."), excluded)


def esri_polygon(rings):
    paths = [Polygon(ring) for ring in rings if len(ring) >= 4]
    outers = [ring for ring in paths if not ring.exterior.is_ccw]
    inners = [ring for ring in paths if ring.exterior.is_ccw]
    return [Polygon(ring.exterior.coords,
                    [hole.exterior.coords for hole in inners if ring.covers(hole.representative_point())])
            for ring in outers]


def shebelle():
    source = SOURCE / "shebelle_emsrcems.meta"
    data = json.loads(source.read_text())
    layer = next(item for item in data["operationalLayers"] if item["title"].startswith("Delineation v2"))
    to_lonlat = Transformer.from_crs(3857, 4326, always_xy=True).transform
    features = layer["featureCollection"]["layers"][0]["featureSet"]["features"]
    floods = [convert(to_lonlat, region) for item in features if item["attributes"]["notation"] == "Flooded area"
              for region in esri_polygon(item["geometry"]["rings"])]
    assert len(floods) >= 30
    domain = box(45.05, 4.50, 45.42, 4.95)
    # Label CEMS flood polygons as wet and nearby radar-stable land as dry.
    path = SOURCE / "shebelle_2019.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as data:
        raster_shape = data["dry_fraction"].shape
        dry = (data["dry_fraction"] >= .8) & (data["valid_fraction"] >= .8) & (data["in_study_country"] == 1)
        likely_inundated = data["new_water_fraction"] >= .50
        country = data["in_study_country"] == 1
    transform = meta["transform"]
    affine = Affine(*transform)
    flood = geometry_mask([make_valid(f) for f in floods], raster_shape, affine, invert=True)
    land = geometry_mask([domain], raster_shape, affine, invert=True) & country
    sample_labels("shebelle", flood, dry & ~likely_inundated, transform,
                  dict(reference="Beledweyne, 2019 Shebelle flood", observation_date="2019-11-04",
                       dataset="Copernicus EMSR404 delineation and Sentinel-1 stable land", nominal_scale_m=100,
                       source_file=source.name, source_sha256=digest(source), dry_source_file=path.name,
                       dry_source_sha256=digest(path),
                       notes="Official flood polygons from the October–November 2019 event plus stable-land controls from the 30 October observation. New sample in the paper’s area."), land)


def from_zip(source, pattern):
    with ZipFile(source) as package:
        candidates = [name for name in package.namelist() if re.search(pattern, name, re.I)]
    assert len(candidates) == 1, (pattern, candidates)
    return gpd.read_file(f"zip://{source}!{candidates[0]}").to_crs(4326)


def demak():
    source = SOURCE / "demak_unosat.zip"
    floods = from_zip(source, r"S1_20240319_FloodExtent_Demak\.shp$").geometry
    area = from_zip(source, r"S1_20240319_AnalysisExtent_Demak\.shp$").geometry.union_all()
    # Clip to the Semarang–Demak study coast.
    domain = area.intersection(box(110.33, -7.13, 111.03, -6.66))
    map_grid("demak", floods, domain, dict(reference="Semarang–Demak, March 2024", observation_date="2024-03-19",
             dataset="UNOSAT product 3810 flood and analysis extent", source_file=source.name, source_sha256=digest(source),
             notes="Same March 2024 flood as the paper. New points sampled from the UNOSAT flood inventory."))


def italy():
    source = SOURCE / "italy_forli.zip"
    with ZipFile(source) as archive:
        paths = archive.namelist()
    ending = "geojson" if any(name.lower().endswith(".geojson") and "observedeventa" in name.lower()
                             for name in paths) else "shp"
    data = from_zip(source, rf"(?<!previous)observedEventA[^/]*\.{ending}$")
    names = {field.lower(): field for field in data.columns}
    assert "notation" in names
    floods = data.loc[data[names["notation"]].str.lower().str.strip().eq("flooded area")].geometry
    assert len(floods)
    product = json.loads((SOURCE / "italy_forli_product.json").read_text())
    from shapely import from_wkt
    area = from_wkt(product["extent"])
    map_grid("italy", floods, area, dict(reference="Forlì, Emilia-Romagna 2023", observation_date="2023-05-17",
             dataset="Copernicus EMSR664 AOI01 first delineation", source_file=source.name, source_sha256=digest(source),
             notes="A May 2023 event within the Italy paper’s 2021–2025 test period, using the official delineation and newly sampled locations."))


if __name__ == "__main__":
    stages = {task.__name__: task for task in (england, shebelle, italy, demak, busan)}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sites", nargs="+", choices=stages)
    args = cli.parse_args()
    POINTS.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {site: pool.submit(stages[site]) for site in args.sites}
        for site, job in jobs.items():
            try:
                job.result()
            except Exception as error:
                print(f"{site}: {type(error).__name__}: {error}", flush=True)
