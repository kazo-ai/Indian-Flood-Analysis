"""Lock an E override of A-dry calls on Indian holdouts, then test it abroad."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SITES = ("laos", "yeoju", "england", "sao_paulo")
MODEL_NAME = "A_with_E_second_opinion"
A_CUTOFF = .24
E_CANDIDATES = [step / 100 for step in range(25, 96)]
A_FLOORS = [step / 100 for step in range(0, 24, 2)]
LOCK_PATH = HERE / "india_rule_lock.json"
COMPARISON = WORK.parent / "outputs/india_150k_A_E_second_opinion_4_sites.csv"

sys.path.insert(0, str(WORK / "india_ae_blend"))
from experiment import (REFERENCE, REFERENCE_SCORES, SAMPLERS, digest, india_points,
                        load_test, locations, write_csv)
import sklearn
from sklearn.metrics import confusion_matrix, roc_auc_score


def predict(a, e, rule):
    original = a > A_CUTOFF
    if not rule["enabled"]:
        return original, np.zeros(len(a), dtype=bool)
    overrides = ~original & (a >= rule["min_A_score"]) & (e > rule["min_E_score_exclusive"])
    return original | overrides, overrides


def classify(y, called, source_scores):
    tn, fp, fn, tp = (int(i) for i in confusion_matrix(y, called, labels=[0, 1]).ravel())
    wet, dry = tp + fn, tn + fp
    return dict(n=len(y), actual_flood=wet, actual_dry=dry, caught_flood=tp, missed_flood=fn,
                false_alarms=fp, true_negatives=tn, accuracy=(tp + tn) / len(y),
                balanced_accuracy=(tp / wet + tn / dry) / 2,
                roc_auc=float(roc_auc_score(y, source_scores)), f1=2 * tp / (2 * tp + fp + fn), recall=tp / wet)


def select(folds):
    candidates = []
    for minimum_a in A_FLOORS:
        for minimum_e in E_CANDIDATES:
            details = dict(enabled=True, min_A_score=minimum_a, min_E_score_exclusive=minimum_e)
            gains, penalties, exclusions = [], [], []
            for region, _, fold in folds:
                y = fold.flood.to_numpy(dtype=bool)
                _, overrides = predict(fold.A_score.to_numpy(), fold.E_score.to_numpy(), details)
                caught = int((y & overrides).sum())
                false = int((~y & overrides).sum())
                gains.append(caught / y.sum())
                penalties.append(false / (~y).sum())
                # Preserve balanced accuracy by requiring recall gain >= false-positive rate gain.
                excludes = caught * (~y).sum() < false * y.sum()
                exclusions.append(excludes)
                details[region + "_additional_floods"] = caught
                details[region + "_additional_false_alarms"] = false
            details.update(valid_all_India_folds=not any(exclusions),
                           mean_India_recall_gain=float(np.mean(gains)),
                           mean_India_added_false_alarm_rate=float(np.mean(penalties)))
            candidates.append(details)
    eligible = [row for row in candidates if row["valid_all_India_folds"] and row["mean_India_recall_gain"] > 0]
    if eligible:
        selected = max(eligible, key=lambda r: (r["mean_India_recall_gain"], -r["mean_India_added_false_alarm_rate"],
                                                 r["min_E_score_exclusive"], r["min_A_score"]))
    else:
        selected = dict(enabled=False, min_A_score=None, min_E_score_exclusive=None,
                        reason="No rule added flood detections while preserving all India fold balanced accuracies.")
    return selected, pd.DataFrame(candidates), len(eligible)


def lock_india():
    settings, folds, checked = india_points()
    assert settings["A"]["cutoff"] == A_CUTOFF and settings["E"]["cutoff"] == E_CANDIDATES[0]
    winner, candidates, eligible = select(folds)
    grid_path = HERE / "india_rule_search.csv"
    india_metrics_path = HERE / "india_rule_metrics.csv"
    write_csv(candidates, grid_path)
    rows = []
    for region, _, fold in folds:
        p, e = fold.A_score.to_numpy(), fold.E_score.to_numpy()
        y = fold.flood.to_numpy()
        called, _ = predict(p, e, winner)
        base = classify(y, p > A_CUTOFF, p)
        updated = classify(y, called, p)
        assert updated["balanced_accuracy"] >= base["balanced_accuracy"] - 1e-12
        rows.extend([dict(region=region, model="A", **base), dict(region=region, model=MODEL_NAME, **updated)])
    write_csv(pd.DataFrame(rows), india_metrics_path)
    inputs = {path.relative_to(WORK).as_posix(): checksum for path, checksum in checked.items()}
    inputs.update({path.relative_to(WORK).as_posix(): digest(path) for path in (india_metrics_path, grid_path)})
    record = dict(base_models=settings, rule=winner, tested_rules=len(candidates), eligible_nontrivial_rules=eligible,
                  India_folds=[region for region, _, _ in folds], inputs=inputs,
                  candidate_grid=dict(A_floors=A_FLOORS, E_cutoffs_exclusive=E_CANDIDATES),
                  fit_policy="Maximize mean India flood recall gain subject to maintaining balanced accuracy in each India fold. "
                             "Break ties by smaller added false-alarm rate, higher E cutoff, then higher A floor.",
                  scoring_policy="A's score and all existing flood calls are preserved. ROC-AUC refers to the unchanged A score.",
                  transfer_acceptance="Additional Laos floods, with no accuracy drop or additional false alarms on the other three sites.")
    draft = LOCK_PATH.with_suffix(".tmp")
    draft.write_text(json.dumps(record, indent=2) + "\n")
    draft.replace(LOCK_PATH)
    print(f"Locked using India only. {eligible}/{len(candidates)} rules met the guard and added detections.", flush=True)
    print(json.dumps(winner, indent=2), flush=True)


def checked_foreign_scores(settings):
    archives = {}
    for site in SITES:
        x, labels = load_test(site)
        extra = [sample(site, locations=locations(site))[0] for sample in SAMPLERS.values()]
        for part in extra:
            assert part.index.equals(x.index)
            x = x.join(part)
        saved = pd.read_csv(REFERENCE / f"{site}_predictions.csv.gz", float_precision="round_trip")
        np.testing.assert_array_equal(saved[["rid", "flood"]], labels[["rid", "flood"]])
        np.testing.assert_allclose(saved.A_score, labels.prior_score, rtol=0, atol=1e-12)
        archives[site] = x, saved
    for key, config in settings["base_models"].items():
        model = joblib.load(WORK / config["model_path"])
        assert list(model.feature_names_in_) == config["columns"]
        for x, saved in archives.values():
            p = model.predict_proba(x[config["columns"]])[:, 1]
            np.testing.assert_allclose(p, saved[key + "_score"], rtol=0, atol=1e-12)
        del model
    return {site: frame for site, (_, frame) in archives.items()}


def score_external():
    settings = json.loads(LOCK_PATH.read_text())
    assert all(digest(WORK / file) == h for file, h in settings["inputs"].items())
    original = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'A'").set_index("site")
    rows, delta = [], []
    for site, scores in checked_foreign_scores(settings).items():
        p = scores.A_score.to_numpy()
        e = scores.E_score.to_numpy()
        y = scores.flood.to_numpy()
        new_call, overrides = predict(p, e, settings["rule"])
        a = p > A_CUTOFF
        np.testing.assert_array_equal(a, scores.A_call.to_numpy())
        assert not (a & ~new_call).any()
        base = classify(y, a, p)
        refit = classify(y, new_call, p)
        np.testing.assert_allclose(list(base.values()), original.loc[site, list(base)].to_numpy(float),
                                   rtol=0, atol=1e-12)
        for name, measures in (("A", base), (MODEL_NAME, refit)):
            rows.append(dict(site=site, model=name, A_cutoff=A_CUTOFF, **measures))
        delta.append(dict(site=site, added_floods=refit["caught_flood"] - base["caught_flood"],
                          added_false_alarms=refit["false_alarms"] - base["false_alarms"],
                          accuracy_delta=refit["accuracy"] - base["accuracy"]))
        write_csv(scores[["rid", "flood", "A_score", "E_score", "A_call"]].assign(
            second_opinion_call=new_call, E_override=overrides), HERE / f"{site}_calls.csv.gz")
    frame = pd.DataFrame(rows)
    changes = pd.DataFrame(delta)
    write_csv(frame, COMPARISON)
    write_csv(changes, HERE / "external_changes.csv")
    print(frame.to_string(index=False), flush=True)
    print(changes.to_string(index=False), flush=True)


if __name__ == "__main__":
    assert sklearn.__version__ == "1.8.0"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    args = parser.parse_args()
    if args.stage == "lock":
        lock_india()
    else:
        score_external()
