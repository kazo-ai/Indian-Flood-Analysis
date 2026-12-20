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


def read_score_raster(directory, record, region):
    path = directory / record["raster"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Unexpected checksum for {path.name}")
    with rasterio.open(path) as raster:
        if (list(raster.transform)[:6] != region["transform"] or raster.crs.to_epsg() != 4326
                or raster.shape != (region["height"], region["width"])):
            raise ValueError(f"Unexpected grid for {path.name}")
        return raster.read(1, masked=True), raster.transform


def build_map_previews(raster_dir, sites=None, baseline_dir=None):
    validation = json.loads((TRANSFER / "outputs" / "ae_external_map_validation.json").read_text())
    regions = validation["regions"]
    sweep = pd.read_csv(TRANSFER / "outputs" / "external_best_accuracy_cutoffs.csv", float_precision="round_trip")
    if baseline_dir is not None:
        baseline_regions = json.loads((TRANSFER / "outputs" / "extra_trees_100k_map_validation.json").read_text())["regions"]
    for site in regions if sites is None else sites:
        region = regions[site]
        stride = math.ceil(max(region["height"], region["width"]) / 300)
        rows = np.arange(stride // 2, region["height"], stride)
        cols = np.arange(stride // 2, region["width"], stride)
        scores = {}
        masks = {}
        full_scores = {}
        for model, record in region["models"].items():
            band, transform = read_score_raster(raster_dir, record, region)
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
            if baseline_dir is not None:
                record = baseline_regions[site]
                baseline, _ = read_score_raster(baseline_dir, record, region)
                build_baseline_grid_counts(site, full_scores, region, best, baseline, record)


def pair_grid_counts(left_scores, right_scores, locked, best):
    np.testing.assert_array_equal(np.ma.getmaskarray(left_scores), np.ma.getmaskarray(right_scores))
    left, right = left_scores.compressed(), right_scores.compressed()
    rows = []
    for policy, (left_cutoff, right_cutoff) in (("locked", locked), ("test_best", best)):
        flags = (left > left_cutoff).astype(np.uint8) + 2 * (right > right_cutoff)
        counts = dict(zip(("neither", "left_only", "right_only", "both"), np.bincount(flags, minlength=4).tolist()))
        rows.append({"policy": policy, "left_cutoff": left_cutoff, "right_cutoff": right_cutoff,
                     "cells": len(left), **counts})
    return pd.DataFrame(rows)


def build_grid_counts(site, rasters, region, best):
    locked = tuple(region["models"][model]["cutoff"] for model in ("A", "E"))
    grid = pair_grid_counts(rasters["A"], rasters["E"], locked, (best["A"], best["E"]))
    grid = grid.rename(columns={"left_cutoff": "a_cutoff", "right_cutoff": "e_cutoff",
                                "left_only": "a_only", "right_only": "e_only"})
    expected = region["locked_cutoff_agreement_pixels"]
    assert grid.loc[0, list(expected)].to_dict() == expected
    assert grid.cells.eq(region["models"]["A"]["valid_pixels"]).all()
    grid.to_csv(DATA / f"{site}_cutoff_grid_counts.csv", index=False)


def build_baseline_grid_counts(site, rasters, region, best, baseline, record):
    pairs = []
    for model, scores in rasters.items():
        locked = (region["models"][model]["cutoff"], record["cutoff"])
        grid = pair_grid_counts(scores, baseline, locked, (best[model], best["100k"]))
        assert grid.cells.eq(record["valid_pixels"]).all()
        assert grid.loc[0, "right_only"] + grid.loc[0, "both"] == record["above_cutoff"]
        pairs.append(grid.assign(partner=model))
    pd.concat(pairs, ignore_index=True).to_csv(DATA / f"{site}_100k_grid_counts.csv", index=False)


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
    parser.add_argument("--baseline-rasters", type=Path, help="Also count coverage for pairs with Extra Trees 100k")
    parser.add_argument("--sites", nargs="+", help="Limit previews to these map areas")
    parser.add_argument("--holdout-predictions", type=Path)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    build_map_previews(args.rasters, args.sites, args.baseline_rasters)
    if args.holdout_predictions:
        build_cutoff_counts(args.holdout_predictions)
