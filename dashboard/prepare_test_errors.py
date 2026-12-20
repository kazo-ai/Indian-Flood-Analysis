"""Export benchmark error maps from the local evaluation workspace."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TRANSFER = Path(__file__).resolve().parents[1] / "research" / "flood-transfer"
DATA = Path(__file__).resolve().parent / "data"


def build_test_errors(work, benchmark_dir):
    sys.path.insert(0, str(work / "india_abc_150k"))
    from locations import get_receipt, locations
    from extract_common import YEOJU, yeoju_points
    from sample_rivers import coordinate_digest

    manifest = json.loads((TRANSFER / "models.json").read_text())
    reference = pd.read_csv(TRANSFER / manifest["reference_metrics"]).set_index(["site", "model"])
    sweep = pd.read_csv(TRANSFER / "outputs/external_best_accuracy_cutoffs.csv",
                        float_precision="round_trip").set_index(["site", "model"])
    archive = work / "india_ae_blend"
    lock = json.loads((archive / "india_blend_lock.json").read_text())
    for model, settings in manifest["models"].items():
        saved = lock["base_models"][model]
        assert saved["model_sha256"] == settings["sha256"] and saved["cutoff"] == settings["cutoff"]

    for site, record in {**manifest["benchmark"], "oman": None}.items():
        if site == "oman":
            roster = pd.read_csv(DATA / "oman_test_points.csv", float_precision="round_trip")
            scores = pd.read_csv(work / "india_def_150k/results/oman_predictions.csv.gz", float_precision="round_trip")
            coords = roster.set_index("rid")
            np.testing.assert_array_equal(roster[["A_score", "E_score"]], scores[["A_score", "E_score"]])
        else:
            roster_path = benchmark_dir / Path(record["path"]).name
            with roster_path.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]
            roster = pd.read_csv(roster_path, usecols=["rid", "flood"])
            assert len(roster) == record["rows"]
            scores = pd.read_csv(archive / f"{site}_predictions.csv.gz", float_precision="round_trip")
        assert roster.rid.is_unique
        np.testing.assert_array_equal(scores[["rid", "flood"]], roster[["rid", "flood"]])

        if site == "laos":
            coords = locations(site)
            coords["flood"] = pd.read_csv(work / "eight_studies/laos_analysis_rows.csv").flood
        elif site == "yeoju":
            coords = yeoju_points(YEOJU, verify_labels=True)
        elif site != "oman":
            coords, _ = get_receipt(site)
        if site in {"laos", "yeoju"}:
            receipt = json.loads((work / f"river_predictor_trial/sampled/{site}.json").read_text())
            assert coordinate_digest(coords) == receipt["coordinate_sha256"]
        np.testing.assert_array_equal(coords.index, roster.rid)
        np.testing.assert_array_equal(coords.flood, roster.flood)

        truth = roster.flood.to_numpy(dtype=bool)
        calls = {}
        for model, settings in manifest["models"].items():
            score = scores[f"{model}_score"]
            call = score.to_numpy() > settings["cutoff"]
            np.testing.assert_array_equal(call, scores[f"{model}_call"])
            expected = reference.loc[(site, model)]
            np.testing.assert_array_equal(
                [(truth & ~call).sum(), (~truth & call).sum()],
                [expected.missed_flood, expected.false_alarms],
            )
            np.testing.assert_allclose(roc_auc_score(truth, score), expected.roc_auc, rtol=0, atol=1e-12)
            calls[model] = call

            best = sweep.loc[(site, model)]
            best_call = score.to_numpy() > best.cutoff
            np.testing.assert_array_equal(
                [(truth & ~best_call).sum(), (~truth & best_call).sum()],
                [best.missed_flood, best.false_alarms],
            )
            calls[f"{model}_test_best"] = best_call

        if site != "laos":
            best = sweep.loc[(site, "100k")]
            baseline = pd.read_csv(work / best.source, float_precision="round_trip")
            np.testing.assert_array_equal(baseline[["rid", "flood"]], roster[["rid", "flood"]])
            score = baseline[best.score_column].to_numpy()
            call = score > best.locked_cutoff
            best_call = score > best.cutoff
            np.testing.assert_allclose([roc_auc_score(truth, score), (truth == call).mean()],
                                       [best.roc_auc, best.locked_accuracy], rtol=0, atol=1e-12)
            np.testing.assert_array_equal([(truth & ~best_call).sum(), (~truth & best_call).sum()],
                                          [best.missed_flood, best.false_alarms])
            calls.update({"100k": call, "100k_test_best": best_call})

        errors = np.logical_or.reduce([truth != call for call in calls.values()])
        data = {"lon": coords.lon.to_numpy(), "lat": coords.lat.to_numpy(),
                "flood": truth, **calls}
        np.savez_compressed(DATA / f"test_errors_{site}.npz", **{key: values[errors] for key, values in data.items()})
        print(f"{site}: {int(errors.sum()):,} locations with an error under either cutoff policy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Original evaluation workspace's work directory")
    parser.add_argument("--benchmark-dir", default=TRANSFER / "local_data", type=Path)
    args = parser.parse_args()
    build_test_errors(args.work.resolve(), args.benchmark_dir.resolve())
