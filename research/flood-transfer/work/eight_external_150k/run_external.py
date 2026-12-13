"""Score new foreign reference samples with the locked 150k India model."""
import argparse
import json
import os
from pathlib import Path
import sys

import ee
import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SOURCE = HERE / "source"
POINTS = HERE / "points"
NEIGHBORS = HERE / "neighborhood"
RESULTS = HERE / "results"
PRIOR = WORK / "river_predictor_trial/results"
PLACES = ("england", "shebelle", "italy", "oman", "demak", "yom", "sao_paulo", "busan")
MAX_PER_CLASS = 600

sys.path[:0] = [str(WORK / "river_predictor_trial"), str(WORK / "india_basin_expansion")]
from run_trial import FEATURES, metrics, sample_file
from sample_rivers import build_layers, digest, sample_place
from sample_features import sample_event_features
from benchmark_locked import load_features
from prepare_points import gfd_masks

COLUMNS = FEATURES["add"]


def sample_labels(site, flood, dry, transform, provenance, eligible=None):
    if eligible is None:
        eligible = np.ones(flood.shape, dtype=bool)
    assert flood.shape == dry.shape == eligible.shape
    dx, _, x0, _, dy, y0 = transform
    # Match nearby controls at a prescribed local distance to the detected/recorded flood.
    unit = 250 if provenance["nominal_scale_m"] == 250 else 100
    flood &= eligible
    distance = distance_transform_edt(~flood)
    dry = dry & (~flood) & eligible & (distance >= 500 / unit) & (distance <= 4000 / unit)
    available = {label: np.flatnonzero(mask) for label, mask in enumerate([dry, flood])}
    n = min(MAX_PER_CLASS, *(len(cells) for cells in available.values()))
    if n < 30:
        raise ValueError(f"{site}: only {n} eligible class pairs")
    rng = np.random.default_rng(42)
    row, col = np.unravel_index(np.concatenate([rng.choice(cells, n, replace=False)
                                              for cells in available.values()]), flood.shape)
    points = pd.DataFrame(dict(lon=x0 + (col + .5) * dx, lat=y0 + (row + .5) * dy,
                               flood=np.repeat([0, 1], n), source_row=row, source_col=col))
    assert points[["lon", "lat"]].notna().all().all() and not points.duplicated(["lon", "lat"]).any()
    points = points.sort_values(["source_row", "source_col"]).reset_index(drop=True)
    points.index.name = "rid"
    out = POINTS / f"{site}_labels.csv"
    points.to_csv(out)
    receipt = dict(provenance, coordinate_file_sha256=digest(out), flood=n, non_flood=n,
                   available_flood=len(available[1]), available_non_flood=len(available[0]),
                   control_distance_m_nominal=[500, 4000], transform=transform, seed=42)
    (POINTS / f"{site}_labels.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{site}: {len(points):,} balanced test locations from {provenance['reference']}", flush=True)


def grid_labels(site, reference, note, *, box=None):
    raster = SOURCE / f"{reference}.npz"
    meta = json.loads(raster.with_suffix(".json").read_text())
    transform = meta["transform"]
    with np.load(raster) as data:
        band = "in_study_country" if "in_study_country" in data else "in_india"
        geography = data[band] == 1
        if box is not None:
            dx, _, x0, _, dy, y0 = transform
            lon = x0 + (np.arange(geography.shape[1]) + .5) * dx
            lat = y0 + (np.arange(geography.shape[0]) + .5) * dy
            west, south, east, north = box
            geography &= (lon >= west)[None, :] & (lon <= east)[None, :] & (lat >= south)[:, None] & (lat <= north)[:, None]
        if "flooded" in data:
            flood, dry = gfd_masks(data, geography)
            date = meta["date_start"]
            rule = "Global Flood Database, at least 2 clear views and 20% clear fraction; at most 10% permanent water."
        else:
            valid = geography & (data["valid_fraction"] >= .80)
            flood = valid & (data["new_water_fraction"] >= .50)
            dry = valid & (data["dry_fraction"] >= .80)
            date = meta["radar_day"]
            rule = "Same-track Sentinel-1 change detection; at least 80% coverage, 50% new water or 80% stable land."
    provenance = dict(site=site, reference=reference, observation_date=date, dataset=meta["dataset"],
                      nominal_scale_m=meta["nominal_scale_m"], label_rule=rule, notes=note,
                      source_file=raster.name, source_sha256=digest(raster))
    sample_labels(site, flood, dry, transform, provenance)


def get_receipt(site):
    path = POINTS / f"{site}_labels.csv"
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == receipt["coordinate_file_sha256"]
    return pd.read_csv(path, index_col="rid", float_precision="round_trip"), receipt


def extract(sites):
    project = os.environ.get("FLOOD_GEE_PROJECT", "flood-20-25-india")
    for site in sites:
        get_receipt(site)
    sample_event_features(sites, POINTS, workers=7, project=project)
    image, projection = build_layers()
    info = projection.getInfo()
    for site in sites:
        points, _ = get_receipt(site)
        sample_place(site, image, projection, info, directory=NEIGHBORS, tile_size=512, locations=points)


def score(sites):
    manifest = json.loads((PRIOR / "india_model_lock.json").read_text())["models"]["add"]
    assert manifest["training_rows"] == 150_000 and manifest["columns"] == COLUMNS and manifest["cutoff"] == .24
    model_path = WORK / manifest["model_path"]
    assert digest(model_path) == manifest["model_sha256"]
    fitted = joblib.load(model_path)
    out = RESULTS / "scores.csv"
    summaries = []
    for site in sites:
        points, info = get_receipt(site)
        receipt = json.loads((POINTS / f"{site}_features.json").read_text())
        assert receipt["label_sha256"] == info["coordinate_file_sha256"]
        assert receipt["feature_sha256"] == digest(POINTS / f"{site}.csv")
        base = load_features(site, POINTS)
        neighbors, _, _ = sample_file(site, directory=NEIGHBORS, locations=points)
        assert points.index.equals(base.index) and points.index.equals(neighbors.index)
        # Match the floating-point inputs used during India fitting.
        x = base.join(neighbors)[COLUMNS].astype(np.float64)
        p = fitted.predict_proba(x)[:, 1]
        y = points.flood.to_numpy()
        predicted = p > .24
        summary = metrics(y, p, .24)
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        assert (tn, fp, fn, tp) == tuple(summary[k] for k in ("true_negatives", "false_alarms", "missed_flood", "caught_flood"))
        np.testing.assert_allclose([summary["accuracy"], summary["roc_auc"], summary["f1"]],
                                   [accuracy_score(y, predicted), roc_auc_score(y, p), f1_score(y, predicted)])
        points.assign(score=p, predicted=predicted.astype(int)).to_csv(RESULTS / f"{site}_predictions.csv")
        summaries.append(dict(site=site, reference=info["reference"], observed=info["observation_date"],
                              label_source=info["dataset"], notes=info["notes"], training_rows=150_000,
                              predictor_families=17, cutoff=.24, **summary))
        print(f"{site}: accuracy {summary['accuracy']:.2%}, AUC {summary['roc_auc']:.4f}", flush=True)
    new = pd.DataFrame(summaries)
    if out.exists():
        existing = pd.read_csv(out)
        new = pd.concat([existing.loc[~existing.site.isin(sites)], new], ignore_index=True)
    order = {site: i for i, site in enumerate(PLACES)}
    new = new.sort_values("site", key=lambda values: values.map(order))
    new.to_csv(out, index=False)


if __name__ == "__main__":
    for folder in (POINTS, RESULTS, NEIGHBORS):
        folder.mkdir(exist_ok=True)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("grid", "extract", "score"))
    cli.add_argument("sites", nargs="+", choices=PLACES)
    args = cli.parse_args()
    if args.stage == "grid":
        sources = {
            "shebelle": ("shebelle_2019", "Independently derived October 2019 Beledweyne flood inventory in the paper’s region and period."),
            "italy": ("italy_2023", "Independently derived Emilia-Romagna May 2023 event, one flood in the paper’s 2021–2025 test period."),
            "oman": ("oman_2024", "Exploratory residual-water sample observed 19 April, after the 14–15 April flash flood. Small sample."),
            "demak": ("demak_2024", "Independently derived Demak March 2024 event sample, same documented flood as the paper."),
            "yom": ("yom_2011", "Independent mapped 2011 event sample in the Sukhothai reach of the Yom River, within the paper’s study period."),
            "sao_paulo": ("sao_paulo_2020", "Exploratory sample of SAR-visible surface water during the 10 February 2020 flood, in the paper’s metro region. Small sample."),
            "busan": ("busan_2003", "Independent Busan sample from Typhoon Maemi during the paper’s 2002–2022 inventory period."),
        }
        for site in args.sites:
            grid_labels(site, *sources[site], box=(99.64, 16.75, 99.98, 17.48) if site == "yom" else None)
    elif args.stage == "extract":
        extract(args.sites)
    else:
        score(args.sites)
