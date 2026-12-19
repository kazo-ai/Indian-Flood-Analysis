"""Build dashboard previews and cutoff counts from the archived research outputs."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT / "research" / "flood-transfer"
DATA = Path(__file__).resolve().parent / "data"
CUTOFF_COMPARISON_SITES = ("yeoju", "england", "sao_paulo", "oman")


def build_map_previews(raster_dir, sites=None):
    validation = json.loads((TRANSFER / "outputs" / "ae_external_map_validation.json").read_text())
    regions = validation["regions"]
    sweep = pd.read_csv(TRANSFER / "outputs" / "external_best_accuracy_cutoffs.csv", float_precision="round_trip")
    for site in regions if sites is None else sites:
        region = regions[site]
        stride = math.ceil(max(region["height"], region["width"]) / 300)
        rows = np.arange(stride // 2, region["height"], stride)
        cols = np.arange(stride // 2, region["width"], stride)
        scores = {}
        masks = {}
        full_scores = {}
        for model, record in region["models"].items():
            path = raster_dir / record["raster"]
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Unexpected checksum for {path.name}")
            with rasterio.open(path) as raster:
                transform = raster.transform
                if list(transform)[:6] != region["transform"]:
                    raise ValueError(f"Unexpected grid for {path.name}")
                band = raster.read(1, masked=True)
                if site in CUTOFF_COMPARISON_SITES:
                    full_scores[model] = band
                values = band[np.ix_(rows, cols)]
                scores[model] = values.filled(np.nan)
                masks[model] = np.ma.getmaskarray(values)
        np.testing.assert_array_equal(masks["A"], masks["E"])
        lon = transform.c + (cols + 0.5) * transform.a
        lat = transform.f + (rows + 0.5) * transform.e
        np.savez_compressed(DATA / f"{site}.npz", lon=lon, lat=lat, **scores)
        if full_scores:
            best = sweep.loc[sweep.site.eq(site)].set_index("model").cutoff.to_dict()
            build_grid_counts(site, full_scores, region, best)


def build_grid_counts(site, rasters, region, best):
    a, e = rasters["A"], rasters["E"]
    np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(e))
    a, e = a.compressed(), e.compressed()
    assert len(a) == len(e) == region["models"]["A"]["valid_pixels"]
    rows = []
    for policy, cutoffs in (("locked", {k: region["models"][k]["cutoff"] for k in ("A", "E")}),
                            ("test_best", best)):
        flags = (a > cutoffs["A"]).astype(np.uint8) + 2 * (e > cutoffs["E"])
        counts = dict(zip(("neither", "a_only", "e_only", "both"), np.bincount(flags, minlength=4).tolist()))
        if policy == "locked":
            assert counts == region["locked_cutoff_agreement_pixels"]
        rows.append({"policy": policy, "a_cutoff": cutoffs["A"], "e_cutoff": cutoffs["E"], "cells": len(a), **counts})
    pd.DataFrame(rows).to_csv(DATA / f"{site}_cutoff_grid_counts.csv", index=False)


def build_cutoff_counts(prediction_path):
    directory = TRANSFER / "work" / "india_def_150k" / "results"
    search = pd.read_csv(directory / "india_cutoff_search.csv")
    locked = pd.read_csv(directory / "india_holdout_scores.csv")
    manifest = json.loads((TRANSFER / "models.json").read_text())
    predictions = pd.read_csv(prediction_path, float_precision="round_trip")
    counts = []
    for public_name, trial_name in {"A": "baseline", "E": "E"}.items():
        candidates = search[search.model_key.eq(trial_name)]
        folds = predictions[predictions.model_key.eq(trial_name)]
        for region, fold in folds.groupby("region"):
            observed = fold.flood.to_numpy(dtype=bool)
            actual_flood = int(observed.sum())
            actual_dry = len(observed) - actual_flood
            called = fold.score.to_numpy()[:, None] > candidates.cutoff.to_numpy()[None, :]
            caught = (called & observed[:, None]).sum(axis=0)
            alarms = (called & ~observed[:, None]).sum(axis=0)
            counts.append(pd.DataFrame({
                "model": public_name, "region": region,
                "cutoff_percent": (100 * candidates.cutoff).round().astype(int).to_numpy(),
                "actual_flood": actual_flood, "actual_dry": actual_dry,
                "caught_flood": caught, "false_alarms": alarms,
            }))
            expected = locked[locked.model_key.eq(trial_name) & locked.region.eq(region)].iloc[0]
            i = np.flatnonzero(candidates.cutoff.eq(manifest["models"][public_name]["cutoff"]))[0]
            np.testing.assert_array_equal([caught[i], alarms[i]], [expected.caught_flood, expected.false_alarms])
    table = pd.concat(counts, ignore_index=True)
    f1 = 2 * table.caught_flood / (table.actual_flood + table.caught_flood + table.false_alarms)
    for public_name, trial_name in {"A": "baseline", "E": "E"}.items():
        observed = table.assign(f1=f1).query("model == @public_name").groupby("cutoff_percent").f1.mean()
        expected = search[search.model_key.eq(trial_name)].sort_values("cutoff").mean_region_f1
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
    table.to_csv(DATA / "india_cutoff_counts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rasters", required=True, type=Path)
    parser.add_argument("--sites", nargs="+", help="Limit previews to these map areas")
    parser.add_argument("--holdout-predictions", type=Path)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    build_map_previews(args.rasters, args.sites)
    if args.holdout_predictions:
        build_cutoff_counts(args.holdout_predictions)
