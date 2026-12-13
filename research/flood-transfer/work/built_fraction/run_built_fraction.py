"""Compare the previous 15 predictors with a 2017 built-up fraction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sample_built_fraction import FEATURE, OUT, DEFAULT_INDIA

HERE = Path(__file__).resolve().parent
PAIRED_PROTOCOL = HERE.parent / "rainfall_ablation"
RESULTS = HERE / "results"
VARIANTS = {"baseline": "15 predictors", "built": "15 + built-up fraction"}
SAMPLED = OUT / "india_built_fraction.csv"
sys.path.insert(0, str(PAIRED_PROTOCOL))
from run import benchmark, digest
from combine import combine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*VARIANTS, "compare"])
    args = parser.parse_args()
    if args.stage == "compare":
        name = "baseline_holdout_predictions.csv.gz"
        refit = pd.read_csv(RESULTS / name, float_precision="round_trip")
        prior = pd.read_csv(PAIRED_PROTOCOL / "results" / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(refit.drop(columns="score"), prior.drop(columns="score"))
        np.testing.assert_allclose(refit.score, prior.score, rtol=0, atol=1e-12)
        combine(RESULTS, VARIANTS)
        return

    if args.stage == "built":
        meta = json.loads((OUT / "metadata.json").read_text())
        assert meta["input_sha256"] == digest(DEFAULT_INDIA) and meta["feature_sha256"] == digest(SAMPLED)
        values = pd.read_csv(SAMPLED, index_col="rid")
        assert list(values) == [FEATURE] and len(values) == 32_000
        assert values[FEATURE].between(0, 1).all()
    benchmark(args.stage, variants=VARIANTS, feature_name=FEATURE, feature_path=SAMPLED, out=RESULTS)


if __name__ == "__main__":
    main()
