"""Create Extra Trees 100k score maps from the validated A/E predictor tiles."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio

from dashboard.data_sources import DATA, EXTERNAL_MAP_VALIDATION, EXTENDED_100K_RESULTS, TRANSFER
from dashboard.prepare_data import CUTOFF_COMPARISON_SITES
from dashboard.prepare_scorecard_100k import read_new_site, refit_100k


def verify_test_scores(work, model, columns, cutoff):
    from run_more import digest, load_features

    for site in CUTOFF_COMPARISON_SITES:
        if site == "yeoju":
            frame = load_features(site, work / "locked_transfer" / "sampled")
            saved = work / "india_events_100k/results/yeoju_predictions.csv.gz"
        else:
            frame, flood = read_new_site(work, site, load_features, digest)
            saved = work / f"extra_trees_100k_additional/{site}_predictions.csv.gz"
        reference = pd.read_csv(saved, index_col="rid", float_precision="round_trip")
        assert frame.index.equals(reference.index)
        if site != "yeoju":
            np.testing.assert_array_equal(flood, reference.flood)
        scores = model.predict_proba(frame[columns].astype(float))[:, 1]
        np.testing.assert_allclose(scores, reference.more_score, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(scores > cutoff, reference.more_score > cutoff)
        print(f"{site}: reproduced all {len(scores):,} saved test scores and cutoff decisions.", flush=True)


def generate(work, output, data_dir=DATA):
    sys.path.insert(0, str(TRANSFER))
    model, checkpoint, columns, cutoff = refit_100k(work)
    from map_ae import predict_region, read_tile_manifest
    from run_more import digest

    expected = pd.read_csv(EXTENDED_100K_RESULTS).refit_sha256.unique().tolist()
    assert expected == [checkpoint], "Refit differs from the archived scorecard refit"
    verify_test_scores(work, model, columns, cutoff)
    sys.path.insert(0, str(TRANSFER / "work/laos_shared"))

    reference = json.loads(EXTERNAL_MAP_VALIDATION.read_text())["regions"]
    output.mkdir(parents=True, exist_ok=True)
    regions = {}
    model_metadata = {"100k": {"columns": columns, "cutoff": cutoff, "sha256": checkpoint,
                              "predictors": 15, "training_rows": 100_000}}
    for site in CUTOFF_COMPARISON_SITES:
        run, tiles = (work / "oman_maps", "tiles_1_360") if site == "oman" else (work / "ae_external/run", "tiles_1_448")
        grids, windows, checks = read_tile_manifest(run / tiles)
        region = reference[site]
        transform, width, height = grids[site]
        assert list(transform)[:6] == region["transform"] and (width, height) == (region["width"], region["height"])
        record = predict_region(site, *grids[site], windows[site], {"100k": model}, model_metadata,
                                (), output, checks[site])["models"]["100k"]
        with rasterio.open(output / record["raster"]) as raster:
            band = raster.read(1, masked=True)
            for comparison in ("A", "E"):
                original = region["models"][comparison]
                original_path = run / "rasters" / original["raster"]
                assert digest(original_path) == original["sha256"]
                with rasterio.open(original_path) as other:
                    assert other.transform == raster.transform and other.crs == raster.crs
                    np.testing.assert_array_equal(raster.read_masks(1), other.read_masks(1))
            with np.load(data_dir / f"{site}.npz", allow_pickle=False) as preview:
                rows = np.rint((preview["lat"] - transform.f) / transform.e - 0.5).astype(int)
                cols = np.rint((preview["lon"] - transform.c) / transform.a - 0.5).astype(int)
                scores = band[np.ix_(rows, cols)].filled(np.nan)
                np.testing.assert_array_equal(np.isfinite(scores), np.isfinite(preview["A"]))
            np.savez_compressed(data_dir / f"{site}_100k.npz", scores=scores)
        regions[site] = record

    receipt = {"model": model_metadata["100k"], "regions": regions}
    (output / "map_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate(args.work.resolve(), args.output.resolve())
