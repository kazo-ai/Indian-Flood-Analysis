"""Render matched-grid susceptibility maps from the frozen India A/E pipelines."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import ee
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.transform import Affine, array_bounds
from rasterio.windows import Window
from scipy.spatial import cKDTree
import sklearn

ROOT = Path(__file__).resolve().parent
MASKED = -99999
NODATA = -9999
REGIONS = {
    "assam": ("Assam", "2020 and 2022 study area", (90.0, 26.0, 92.5, 27.0)),
    "bihar": ("Bihar", "2020 study area", (85.0, 25.6, 87.8, 26.6)),
    "kerala": ("Kerala", "2018 study area", (76.2, 9.0, 77.0, 10.5)),
    "laos": ("Nam Ngum, Laos", "Benchmark point envelope", (101.95, 18.05, 103.28, 19.59)),
    "yeoju": ("Yeoju, South Korea", "Archived inventory grid", (127.3981, 37.1349, 127.7689, 37.4405)),
    "england": ("Lower Severn, England", "July 2007 study area", (-2.56, 51.77, -2.05, 52.31)),
    "sao_paulo": ("São Paulo, Brazil", "February 2020 study area", (-47.0, -23.72, -46.24, -23.36)),
    "oman": ("Al Mudhaibi, Oman", "April 2024 study area", (57.85, 22.32, 58.45, 22.83)),
}
INDIA_REGIONS = ("assam", "bihar", "kerala")
EXTERNAL_REGIONS = ("laos", "yeoju", "england", "sao_paulo")
RIVER_ARCHIVES = {
    "england": ("europe",),
    "sao_paulo": ("south_america",),
    "oman": ("asia", "africa", "europe"),
}


def load_sources(research):
    work = research / "work"
    for subdir in ("laos_shared", "locked_transfer", "river_predictor_trial",
                   "india_abc_150k", "india_def_150k"):
        sys.path.insert(0, str(work / subdir))
    from curve_number import ASSET as curve_asset
    from drainage import build_layer
    from extract_common import extra_predictors, point_values, predictors
    from permanent_water import ASSET as water_asset, EARTH_M, LIMIT_M, unit_vectors
    from sample_rivers import build_layers
    from soil import ASSET as soil_asset

    base, srtm = predictors()
    common = base.addBands(extra_predictors()).reproject(srtm)
    rivers, merit = build_layers()
    drainage, _, _ = build_layer()
    # The E training snapshot scaled the normalized 2 km kernel by its cell count.
    density = drainage.toDouble().multiply(1465).rename("drainage_density_2km")
    raw_curve = ee.Image(curve_asset).select([0], ["curve_number"])
    curve = raw_curve.updateMask(raw_curve.gt(0).And(raw_curve.lte(100))).toFloat()
    raw_soil = ee.Image(soil_asset).select("b1")
    soil = raw_soil.updateMask(raw_soil.gt(0)).multiply(0.0001).toFloat()
    soil = soil.rename("saturated_conductivity_topsoil_cm_day")
    image = common.addBands([rivers, density, curve, soil])
    stack = image.toDouble().unmask(MASKED, False)

    collection = ee.ImageCollection(water_asset).filterDate("1984-01-01", "2000-01-01")
    collection = collection.select("waterClass")
    native = collection.first().projection()
    water_grid = Affine(*native.getInfo()["transform"]) * Affine.scale(3)
    water = (collection.map(lambda img: img.eq(3).unmask(0, False))
             .sum().setDefaultProjection(native).gte(2)
             .reduceResolution(ee.Reducer.max(), maxPixels=32)
             .reproject(ee.Projection("EPSG:4326", list(water_grid)[:6]))
             .unmask(0, False).rename("permanent").toByte())
    return (image, stack, Affine(*merit.getInfo()["transform"]), merit, point_values,
            water, water_grid, EARTH_M, LIMIT_M, unit_vectors)


def bounds_grid(bounds, native, stride):
    west, south, east, north = bounds
    grid = native * Affine.translation(0.5, 0.5) * Affine.scale(stride)
    col0, row0 = ~grid * (west, north)
    col1, row1 = ~grid * (east, south)
    # Select centers within the study-area bounds, excluding the far edge.
    c0, r0, c1, r1 = (math.ceil(v - 1e-7) for v in (col0, row0, col1, row1))
    transform = grid * Affine.translation(c0 - 0.5, r0 - 0.5)
    return transform, c1 - c0, r1 - r0


def pixels(image, transform, width, height):
    grid = {
        "crsCode": "EPSG:4326",
        "dimensions": {"width": width, "height": height},
        "affineTransform": {
            "scaleX": transform.a, "scaleY": transform.e,
            "translateX": transform.c, "translateY": transform.f,
            "shearX": 0, "shearY": 0,
        },
    }
    for attempt in range(5):
        try:
            values = ee.data.computePixels({
                "expression": image, "fileFormat": "NUMPY_NDARRAY", "grid": grid,
            })
            if values.shape != (height, width):
                raise ValueError(f"Unexpected Earth Engine raster shape {values.shape}")
            return values
        except (ee.EEException, OSError) as exc:
            if attempt == 4:
                raise
            print(f"Retrying Earth Engine tile: {str(exc).splitlines()[0][:200]}", flush=True)
            time.sleep(min(45, 5 * 2**attempt))


def centers(transform, width, height):
    col, row = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    lon, lat = transform * (col.ravel(), row.ravel())
    return pd.DataFrame({"lon": lon, "lat": lat})


def water_features(points, bounds, image, native, earth_radius, limit, unit_vectors):
    west, south, east, north = bounds
    min_cos = np.cos(np.deg2rad(max(abs(south), abs(north)) + 1))
    pad_y = math.ceil(limit / (abs(native.e) * 111195.08)) + 3
    pad_x = math.ceil(limit / (native.a * 111195.08 * min_cos)) + 3
    col0, row0 = ~native * (west, north)
    col1, row1 = ~native * (east, south)
    col0, row0 = math.floor(col0) - pad_x, math.floor(row0) - pad_y
    width = math.ceil(col1) + pad_x - col0
    height = math.ceil(row1) + pad_y - row0
    transform = native * Affine.translation(col0, row0)
    water = pixels(image, transform, width, height)["permanent"]
    if not np.isin(water, [0, 1]).all():
        raise ValueError("Persistent-water archive returned invalid values")
    col, row = ~transform * (points.lon.to_numpy(), points.lat.to_numpy())
    on_water = water[np.floor(row).astype(int), np.floor(col).astype(int)].astype(bool)
    water_row, water_col = np.nonzero(water)
    values = np.full(len(points), limit, dtype=float)
    if len(water_row):
        lon, lat = transform * (water_col + 0.5, water_row + 0.5)
        tree = cKDTree(unit_vectors(lon, lat))
        max_chord = 2 * np.sin(limit / (2 * earth_radius))
        chord, _ = tree.query(unit_vectors(points.lon, points.lat), distance_upper_bound=max_chord)
        finite = np.isfinite(chord)
        values[finite] = 2 * earth_radius * np.arcsin(chord[finite] / 2)
    return values, on_water


def extract_tile(region, transform, window, sources, cache):
    _, stack, _, _, _, water, native, radius, limit, vectors = sources
    row, col = int(window.row_off), int(window.col_off)
    width, height = int(window.width), int(window.height)
    path = cache / f"{region}_{row}_{col}.npz"
    if path.exists():
        return path
    tile = transform * Affine.translation(col, row)
    values = pixels(stack, tile, width, height)
    points = centers(tile, width, height)
    bounds = array_bounds(height, width, tile)
    distance, on_water = water_features(points, bounds, water, native, radius, limit, vectors)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, pixels=values, distance=distance, on_water=on_water)
    path.with_suffix(".tmp").replace(path)
    return path


def tile_frame(path):
    from evaluate import add_aspect

    with np.load(path) as cache:
        values = cache["pixels"]
        frame = pd.DataFrame({name: values[name].ravel() for name in values.dtype.names})
        frame = frame.replace(MASKED, np.nan)
        frame.insert(len(frame.columns), "permanent_water_distance_m", cache["distance"])
        valid = ~cache["on_water"] & frame["elevation"].notna() & frame["hand"].notna()
    add_aspect(frame)
    frame["distance_to_river"] = frame["distance_to_river"].clip(upper=5000)
    return frame, valid.to_numpy()


def verify_samples(region, paths, transform, sources):
    image, _, _, merit, point_values, *_ = sources
    records = []
    points = []
    for window, path in list(paths.items())[::max(1, len(paths) // 4)]:
        row, col = int(window.row_off), int(window.col_off)
        frame, valid = tile_frame(path)
        rows = np.flatnonzero(valid)
        if not len(rows):
            continue
        take = rows[np.linspace(0, len(rows) - 1, min(8, len(rows)), dtype=int)]
        coords = centers(transform * Affine.translation(col, row), int(window.width), int(window.height))
        points.append(coords.iloc[take])
        records.append(frame.iloc[take])
    coords = pd.concat(points, ignore_index=True)
    expected = pd.concat(records, ignore_index=True)
    bands = image.bandNames().getInfo()
    direct = point_values(image, merit, bands, coords).reindex(coords.index).astype(float)
    direct["distance_to_river"] = direct["distance_to_river"].clip(upper=5000)
    np.testing.assert_allclose(expected[bands], direct[bands], rtol=1e-6, atol=1e-5, equal_nan=True)
    print(f"{region}: {len(coords)} raster centers agree with direct samples", flush=True)
    return len(coords)


def load_models(research, model_root, manifest):
    if sklearn.__version__ != manifest["versions"]["scikit-learn"]:
        raise ValueError("Use the scikit-learn version listed in models.json")
    benchmark = research / manifest["benchmark"]["laos"]["path"]
    data = pd.read_csv(benchmark) if benchmark.is_file() else None
    reference = pd.read_csv(research / manifest["reference_metrics"]).set_index(["site", "model"])
    models = {}
    for name, meta in manifest["models"].items():
        path = model_root / meta["path"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"Model {name} does not match its released checkpoint")
        model = joblib.load(path)
        if list(model.feature_names_in_) != meta["columns"] or list(model.classes_) != [0, 1]:
            raise ValueError(f"Model {name} has an unexpected schema")
        if data is not None:
            score = model.predict_proba(data[meta["columns"]].astype(float))[:, 1]
            accuracy = ((score > meta["cutoff"]) == data.flood).mean()
            np.testing.assert_allclose(accuracy, reference.loc[("laos", name), "accuracy"])
        models[name] = model
        print(f"Verified Model {name} checkpoint and input schema", flush=True)
    return models


def predict_region(region, transform, width, height, paths, models, metadata,
                   hydro_rivers, output, checks):
    _, _, bounds = REGIONS[region]
    if any("stream_order" in spec["columns"] for spec in metadata.values()):
        from stream_order import nearest

        rivers = read_rivers(bounds, hydro_rivers)
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1, "dtype": "float64",
        "crs": "EPSG:4326", "transform": transform, "nodata": NODATA, "compress": "deflate",
        "predictor": 3, "tiled": True,
    }
    stats = {}
    for name, model in models.items():
        meta = metadata[name]
        path = output / f"{region}_model_{name.lower()}.tif"
        columns = meta["columns"]
        missing = dict.fromkeys(columns, 0)
        with rasterio.open(path.with_suffix(".tmp"), "w", **profile) as dst:
            dst.set_band_description(1, "Flood susceptibility score")
            dst.update_tags(model=name, checkpoint_sha256=meta["sha256"],
                            predictor_families=meta["predictors"], cutoff=meta["cutoff"],
                            training_rows=meta["training_rows"])
            for window, tile_path in paths.items():
                frame, valid = tile_frame(tile_path)
                coords = centers(transform * Affine.translation(window.col_off, window.row_off),
                                 int(window.width), int(window.height))
                frame = frame.loc[valid].copy()
                tile_scores = np.full(len(valid), NODATA, dtype=float)
                if valid.any():
                    if "stream_order" in columns:
                        frame["stream_order"] = nearest(coords.loc[valid], rivers)["stream_order"]
                    x = frame[columns].astype(float)
                    for col, count in x.isna().sum().items():
                        missing[col] += int(count)
                    p = model.predict_proba(x)[:, 1]
                    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                        raise ValueError(f"Invalid probability in {region} Model {name}")
                    tile_scores[valid] = p
                dst.write(tile_scores.reshape(int(window.height), int(window.width)), 1, window=window)
        path.with_suffix(".tmp").replace(path)
        with rasterio.open(path) as src:
            score = src.read(1, masked=True).compressed()
            if src.crs.to_epsg() != 4326 or src.transform != transform or src.shape != (height, width) or not len(score):
                raise ValueError(f"Invalid output geometry or missing scores: {path}")
        stats[name] = {
            "raster": path.name, "valid_pixels": len(score), "cutoff": meta["cutoff"],
            "above_cutoff": int(np.count_nonzero(score > meta["cutoff"])),
            "score_min": float(score.min()), "score_max": float(score.max()),
            "pixels_with_missing_predictor_by_column": missing,
        }
        with path.open("rb") as stream:
            stats[name]["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"{region} Model {name}: mapped {len(score):,} valid cells", flush=True)
    if "A" in stats and "E" in stats:
        with rasterio.open(output / stats["A"]["raster"]) as a, rasterio.open(output / stats["E"]["raster"]) as e:
            np.testing.assert_array_equal(a.read_masks(1), e.read_masks(1))
    return {"bbox": bounds, "width": width, "height": height, "transform": list(transform)[:6],
            "direct_raster_center_checks": checks, "models": stats}


def read_rivers(bounds, hydro_rivers):
    west, south, east, north = bounds
    layers = []
    archives = (hydro_rivers,) if isinstance(hydro_rivers, Path) else hydro_rivers
    for path in archives:
        with ZipFile(path) as archive:
            (shape,) = [name for name in archive.namelist() if Path(name).suffix.lower() == ".shp"]
        layer = f"zip://{path.resolve()}!{shape}"
        rivers = pyogrio.read_dataframe(layer, columns=["HYRIV_ID", "ORD_STRA"],
                                        bbox=(west - 1, south - 1, east + 1, north + 1), use_arrow=True)
        if not rivers.empty:
            layers.append(rivers)
    return pd.concat(layers, ignore_index=True).drop_duplicates("HYRIV_ID")


def display_ratio(bounds):
    west, south, east, north = bounds
    return max(0.77, (east - west) * np.cos(np.deg2rad((north + south) / 2)) / (north - south))


def plot_group(regions):
    if set(regions) == {"oman"}:
        return "oman", "Al Mudhaibi study area"
    if set(regions).issubset(INDIA_REGIONS):
        return "india", "original study areas"
    if set(regions).issubset(EXTERNAL_REGIONS):
        return "external", "external benchmark areas"
    return "study_areas", "study areas"


def format_longitude(degrees, _):
    return f"{abs(degrees):g}°{'W' if degrees < 0 else 'E'}"


def format_latitude(degrees, _):
    return f"{abs(degrees):g}°{'S' if degrees < 0 else 'N'}"


def render(regions, stats, raster_dir, figure, arc_seconds):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 12,
        "axes.labelcolor": "#23354b", "xtick.color": "#42556a", "ytick.color": "#42556a",
        "axes.edgecolor": "#8a9bad", "axes.linewidth": 0.6,
    })
    cmap = matplotlib.colormaps["YlOrRd"].with_extremes(bad="#dbe5ed")
    norm = Normalize(0, 1)
    fig = plt.figure(figsize=(14.2, 8.3), facecolor="#ffffff")
    ratios = [display_ratio(REGIONS[region][2]) for region in regions]
    gs = fig.add_gridspec(2, len(regions), left=0.13, right=0.96, top=0.81, bottom=0.21,
                          hspace=0.29, wspace=0.24, width_ratios=ratios)
    fig.text(0.105, 0.955, f"Flood susceptibility across the {plot_group(regions)[1]}",
             fontsize=21, fontweight="bold", color="#17283a", va="top")
    fig.text(0.105, 0.904, f"Frozen Extra Trees models · 150,000 Indian training rows each · {arc_seconds:g} arc-second grid",
             fontsize=11, color="#42556a", va="top")
    for i, model in enumerate(("A", "E")):
        for j, region in enumerate(regions):
            title, dates, _ = REGIONS[region]
            ax = fig.add_subplot(gs[i, j])
            with rasterio.open(raster_dir / stats[region]["models"][model]["raster"]) as src:
                bounds = src.bounds
                lat = (bounds.top + bounds.bottom) / 2
                im = ax.imshow(src.read(1, masked=True), cmap=cmap, norm=norm,
                               extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                               aspect=1 / np.cos(np.deg2rad(lat)), interpolation="nearest")
            ax.xaxis.set_major_locator(MaxNLocator(3 if region in ("kerala", "yeoju", "england") else 4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(format_longitude))
            ax.yaxis.set_major_formatter(FuncFormatter(format_latitude))
            ax.tick_params(labelsize=8, length=2)
            if i == 0:
                ax.set_title(f"{title}\n{dates}", color="#17283a", fontweight="bold", pad=8)
    fig.text(0.035, 0.665, "Model A\n17 families", color="#17283a", fontweight="bold", fontsize=11, va="center")
    fig.text(0.035, 0.315, "Model E\n19 families", color="#17283a", fontweight="bold", fontsize=11, va="center")
    colorbar = fig.colorbar(im, cax=fig.add_axes((0.20, 0.115, 0.58, 0.021)), orientation="horizontal")
    colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    colorbar.set_label("Flood susceptibility score")
    fig.text(0.105, 0.035, "Gray pixels indicate permanent water or missing terrain coverage.",
             fontsize=9, color="#42556a")
    fig.savefig(figure, dpi=175)
    plt.close(fig)


def render_agreement(regions, stats, raster_dir, figure):
    colors = ["#dce6ec", "#cf6625", "#177f83", "#342458"]
    labels = ["Neither above cutoff", "A only", "E only", "Both above cutoff"]
    cmap = ListedColormap(colors).with_extremes(bad="#f5f6f8")
    norm = BoundaryNorm(np.arange(-0.5, 4), cmap.N)
    ratios = [display_ratio(REGIONS[region][2]) for region in regions]
    fig, axes = plt.subplots(1, len(regions), figsize=(14.2, 5), squeeze=False, width_ratios=ratios)
    fig.subplots_adjust(left=0.085, right=0.96, top=0.78, bottom=0.22, wspace=0.27)
    fig.text(0.085, 0.94, "Where Models A and E flag flood susceptibility",
             fontsize=21, fontweight="bold", color="#17283a", va="top")
    fig.text(0.085, 0.855, "Locked India cutoffs · Model A > 0.24 · Model E > 0.25",
             fontsize=11, color="#42556a", va="top")
    totals = {}
    for ax, region in zip(axes[0], regions):
        a_meta, e_meta = (stats[region]["models"][name] for name in ("A", "E"))
        with rasterio.open(raster_dir / a_meta["raster"]) as a, rasterio.open(raster_dir / e_meta["raster"]) as e:
            a_hi = a.read(1, masked=True) > a_meta["cutoff"]
            e_hi = e.read(1, masked=True) > e_meta["cutoff"]
            categories = a_hi.astype(np.uint8) + 2 * e_hi.astype(np.uint8)
            bounds = a.bounds
        counts = np.bincount(categories.compressed(), minlength=4)
        totals[region] = dict(zip(("neither", "a_only", "e_only", "both"), counts.tolist()))
        title = REGIONS[region][0]
        lat = (bounds.top + bounds.bottom) / 2
        ax.imshow(categories, cmap=cmap, norm=norm, interpolation="nearest",
                  extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                  aspect=1 / np.cos(np.deg2rad(lat)))
        ax.set_title(title, color="#17283a", fontweight="bold")
        ax.xaxis.set_major_locator(MaxNLocator(3 if region in ("kerala", "yeoju", "england") else 4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FuncFormatter(format_longitude))
        ax.yaxis.set_major_formatter(FuncFormatter(format_latitude))
        ax.tick_params(labelsize=8, length=2)
    handles = [Patch(facecolor=color, edgecolor="#8291a3", linewidth=0.5, label=label)
               for color, label in zip([*colors, "#f5f6f8"], [*labels, "Masked"])]
    fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.075), frameon=False)
    fig.savefig(figure, dpi=175)
    plt.close(fig)
    return totals


def make_figures(output, receipt):
    stats = receipt["regions"]
    rasters = output / "rasters"
    group, _ = plot_group(stats)
    render(list(stats), stats, rasters, output / f"ae_susceptibility_{group}.png",
           receipt["grid_arc_seconds"])
    counts = render_agreement(list(stats), stats, rasters, output / f"ae_cutoff_agreement_{group}.png")
    for region, result in stats.items():
        models = result["models"]
        totals = counts[region]
        if (sum(totals.values()) != models["A"]["valid_pixels"]
                or totals["a_only"] + totals["both"] != models["A"]["above_cutoff"]
                or totals["e_only"] + totals["both"] != models["E"]["above_cutoff"]):
            raise ValueError(f"Cutoff map counts do not match {region} score rasters")
        result["locked_cutoff_agreement_pixels"] = totals
    (output / "map_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=ROOT, help="Published flood-transfer directory")
    parser.add_argument("--model-root", type=Path, help="Root containing model paths from models.json")
    parser.add_argument("--hydrorivers", type=Path, help="HydroRIVERS v1.0 Asia shapefile ZIP")
    parser.add_argument("--hydrorivers-africa", type=Path, help="HydroRIVERS Africa shapefile ZIP")
    parser.add_argument("--hydrorivers-europe", type=Path, help="HydroRIVERS Europe and Middle East ZIP")
    parser.add_argument("--hydrorivers-south-america", type=Path, help="HydroRIVERS South America ZIP")
    parser.add_argument("--project", default=os.environ.get("FLOOD_GEE_PROJECT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regions", nargs="+", choices=REGIONS, default=INDIA_REGIONS)
    parser.add_argument("--stride", type=int, default=1, help="Sample every Nth MERIT cell")
    parser.add_argument("--tile-size", type=int, default=448)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stage", choices=("fetch", "render", "figures", "all"), default="all")
    args = parser.parse_args()
    if args.stage == "figures":
        receipt = json.loads((args.output / "map_validation.json").read_text())
        make_figures(args.output, receipt)
        return
    if args.stage != "render" and not args.project:
        parser.error("Set FLOOD_GEE_PROJECT or pass --project")
    river_paths = {"asia": args.hydrorivers, "africa": args.hydrorivers_africa, "europe": args.hydrorivers_europe,
                   "south_america": args.hydrorivers_south_america}
    if args.stage != "fetch":
        for region in args.regions:
            for name in RIVER_ARCHIVES.get(region, ("asia",)):
                archive = river_paths[name]
                if archive is None or not archive.is_file():
                    parser.error(f"Pass the HydroRIVERS {name} shapefile ZIP for {REGIONS[region][0]}")
    if args.stride < 1 or not 1 <= args.tile_size <= 500 or args.workers < 1:
        parser.error("Use positive stride and workers and a tile size of 1 to 500")

    cache = args.output / f"tiles_{args.stride}_{args.tile_size}"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.research / "models.json").read_text())
    if args.stage == "render":
        sys.path[:0] = [str(args.research / "work" / sub)
                       for sub in ("laos_shared", "locked_transfer", "river_predictor_trial",
                                   "india_abc_150k", "india_def_150k")]
        grid, windows, checks = read_tile_manifest(cache)
    else:
        ee.Initialize(project=args.project)
        ee.data.setDeadline(180_000)
        sources = load_sources(args.research)
        grid, windows, checks = {}, {}, {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {}
            for region in args.regions:
                *_, bounds = REGIONS[region]
                transform, width, height = bounds_grid(bounds, sources[2], args.stride)
                grid[region] = transform, width, height
                windows[region] = {}
                size = args.tile_size
                for row in range(0, height, size):
                    for col in range(0, width, size):
                        window = Window(col, row, min(size, width - col), min(size, height - row))
                        job = pool.submit(extract_tile, region, transform, window, sources, cache)
                        jobs[job] = region, window
            for job in as_completed(jobs):
                region, window = jobs[job]
                path = job.result()
                windows[region][window] = path
                print(f"Cached {path.name} ({len(windows[region])} tiles for {region})", flush=True)
        for region in args.regions:
            windows[region] = dict(sorted(windows[region].items(), key=lambda item: (item[0].row_off, item[0].col_off)))
            checks[region] = verify_samples(region, windows[region], grid[region][0], sources)
        record = {region: {"grid": [list(grid[region][0])[:6], *grid[region][1:]], "checks": checks[region],
                           "windows": [[list(window.flatten()), path.name] for window, path in windows[region].items()]}
                  for region in args.regions}
        (cache / "tiles.json").write_text(json.dumps(record, indent=2) + "\n")
    if args.stage == "fetch":
        return

    models = load_models(args.research, args.model_root or args.research, manifest)
    rasters = args.output / "rasters"
    rasters.mkdir(exist_ok=True)
    stats = {}
    for region in args.regions:
        archives = [river_paths[name] for name in RIVER_ARCHIVES.get(region, ("asia",))]
        stats[region] = predict_region(region, *grid[region], windows[region], models, manifest["models"],
                                       archives, rasters, checks[region])
    receipt = {"crs": "EPSG:4326", "grid_arc_seconds": args.stride * 3,
               "versions": {"scikit-learn": sklearn.__version__, "rasterio": rasterio.__version__,
                            "earthengine-api": ee.__version__},
               "model_sha256": {key: record["sha256"] for key, record in manifest["models"].items()},
               "regions": stats}
    (args.output / "map_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    make_figures(args.output, receipt)


def read_tile_manifest(cache):
    record = json.loads((cache / "tiles.json").read_text())
    grids = {k: (Affine(*v["grid"][0]), *v["grid"][1:]) for k, v in record.items()}
    windows = {k: {Window(*coords): cache / name for coords, name in v["windows"]} for k, v in record.items()}
    checks = {k: v["checks"] for k, v in record.items()}
    return grids, windows, checks


if __name__ == "__main__":
    main()
