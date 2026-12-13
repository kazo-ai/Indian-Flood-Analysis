"""Lock and evaluate the India-trained built-up fraction comparison."""
from __future__ import annotations

import argparse
import json
import sys

from run_built_fraction import DEFAULT_INDIA, FEATURE, HERE, OUT, PAIRED_PROTOCOL, RESULTS, SAMPLED, VARIANTS, digest

sys.path.insert(0, str(PAIRED_PROTOCOL))
from transfer import lock_india, score_external


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    args = parser.parse_args()
    output = HERE / "transfer_results"
    output.mkdir(exist_ok=True)
    if args.stage == "lock":
        snapshot = json.loads((OUT / "metadata.json").read_text())
        assert snapshot["input_sha256"] == digest(DEFAULT_INDIA) and snapshot["feature_sha256"] == digest(SAMPLED)
        lock_india(output, variants=VARIANTS, feature_name=FEATURE, india_feature=SAMPLED, holdouts=RESULTS)
    else:
        score_external(output, feature_name=FEATURE, external_features=HERE / "external_built_fraction",
                       missing_column="missing_built_up_fraction")
