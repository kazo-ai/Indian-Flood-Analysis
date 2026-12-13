"""Tune a conservative ponding override on India only and score the locked rule."""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from data import (HERE, WORK, RULE, LOWER_RUN, REFERENCE_SCORES, SITES, URBAN, CUTOFF, FAR_M, MIN_SCORES,
                  LOWER_MIN_SCORES, MIN_FRACTIONS, FRACTION, RADIUS_M, MIN_DEPTH_M, MIN_COVERAGE,
                  digest, india, external, eligible, paths, write_csv, write_json, metrics, verify_metrics)
from sample_rivers import coordinate_digest

OUT = WORK.parent / "outputs/india_150k_A_ponding_4_sites.csv"
SUBGROUP = OUT.with_name("india_150k_A_ponding_sao_paulo_by_river_distance.csv")
SEARCH = HERE / "india_rule_search.csv"
INDIA_METRICS = HERE / "india_holdout_comparison.csv"
REFERENCE_POINTS = WORK / "india_a_urban_predictors/sao_paulo_point_comparison.csv"
PROMOTED_SCORE = float(np.nextafter(CUTOFF, 1.0))
NAMES = ("A", "A_ponding")


def load_feature(site, points, coords, minimum, run=HERE):
    out, receipt = paths(site, run)
    spec = json.loads(receipt.read_text())
    target = points.index[eligible(points, minimum)]
    data = pd.read_csv(out, index_col="rid", dtype={FRACTION: float, "rid": int}, float_precision="round_trip")
    assert data.index.equals(target.sort_values()) and len(data) == spec["rows"]
    assert spec["roster_coordinate_sha256"] == coordinate_digest(coords)
    assert spec["target_coordinate_sha256"] == coordinate_digest(coords.loc[target])
    assert spec["feature_sha256"] == digest(out)
    assert (spec["radius_m"], spec["minimum_depth_m"], spec["minimum_coverage"], spec["minimum_a_score"]) == (
        RADIUS_M, MIN_DEPTH_M, MIN_COVERAGE, minimum)
    return points.join(data[[FRACTION]]), (out, receipt)


def flags(points, setting):
    return eligible(points, setting["minimum_a_score"]) & points[FRACTION].ge(setting["minimum_ponding_fraction"])


def decisions(points, setting):
    frame = points.rename(columns={"score": "A_score"}).copy()
    promoted = flags(points, setting) if setting["enabled"] else pd.Series(False, index=points.index)
    frame["A_ponding_score"] = frame.A_score.mask(promoted, PROMOTED_SCORE)
    frame["A_call"] = frame.A_score.gt(CUTOFF).astype(int)
    frame["A_ponding_call"] = frame.A_ponding_score.gt(CUTOFF).astype(int)
    assert (frame.A_ponding_call - frame.A_call).eq(promoted).all()
    frame["ponding_promoted"] = promoted
    return frame


def contest(points, score_min, fraction_min):
    setting = dict(minimum_a_score=score_min, minimum_ponding_fraction=fraction_min)
    flagged = points.loc[flags(points, setting), ["region", "flood"]]
    counts = (flagged.assign(extra_flood=flagged.flood, extra_false_alarm=1 - flagged.flood)
              .groupby("region")[["extra_flood", "extra_false_alarm"]].sum()
              .reindex(points.region.unique(), fill_value=0))
    gain = counts.extra_flood - counts.extra_false_alarm
    accuracy_change = gain / points.groupby("region").size().reindex(counts.index)
    urban_caught = int(counts.loc[list(URBAN), "extra_flood"].sum())
    setting.update(urban_extra_floods=urban_caught, total_extra_floods=int(counts.extra_flood.sum()),
                   total_extra_false_alarms=int(counts.extra_false_alarm.sum()), worst_fold_gain=int(gain.min()),
                   worst_accuracy_change=float(accuracy_change.min()),
                   meets_india_guard=bool(gain.min() >= 0 and urban_caught > 0))
    for region in counts.index:
        setting[f"{region}_extra_floods"] = int(counts.loc[region, "extra_flood"])
        setting[f"{region}_extra_false_alarms"] = int(counts.loc[region, "extra_false_alarm"])
    return setting


def record(frame, model):
    y = frame.flood.to_numpy()
    score = frame[model + "_score"].to_numpy()
    return dict(model=model, cutoff=CUTOFF, actual_dry=int((y == 0).sum()), **metrics(y, score, CUTOFF))


def lock(run=HERE):
    score_grid = LOWER_MIN_SCORES if run == LOWER_RUN else MIN_SCORES
    points, coords, checks = india()
    if run == LOWER_RUN:
        previous = json.loads(RULE.read_text())
        assert previous["baseline_cutoff"] == CUTOFF
        assert max(score_grid) < previous["selected"]["minimum_a_score"]
        checks[RULE] = digest(RULE)
    points, sources = load_feature("india", points, coords, min(score_grid), run)
    trials = [contest(points, a, p) for a, p in itertools.product(score_grid, MIN_FRACTIONS)]
    feasible = [row for row in trials if row["meets_india_guard"]]
    detections = [row for row in trials if row["total_extra_floods"] > 0]
    candidates = feasible or detections or trials
    selected = max(candidates, key=lambda row: (row["worst_accuracy_change"] if not feasible else 0,
                                                 row["urban_extra_floods"], row["total_extra_floods"],
                                                 -row["total_extra_false_alarms"], row["minimum_a_score"],
                                                 row["minimum_ponding_fraction"])) | {"enabled": True}
    search_path, holdout_path = run / SEARCH.name, run / INDIA_METRICS.name
    write_csv(pd.DataFrame(trials), search_path)
    scored = decisions(points, selected)
    rows = []
    for name, fold in scored.groupby("region", sort=False):
        rows.extend(dict(region=name, **record(fold, key)) for key in NAMES)
    write_csv(pd.DataFrame(rows), holdout_path)
    checks.update({path: digest(path) for path in (*sources, search_path, holdout_path)})
    settings = dict(
        baseline_cutoff=CUTOFF, river_distance_strictly_greater_m=FAR_M, minimum_depression_depth_m=MIN_DEPTH_M,
        neighborhood_radius_m=RADIUS_M, minimum_terrain_coverage=MIN_COVERAGE,
        promoted_score=PROMOTED_SCORE,
        rule="For A calls dry farther than 1 km from the mapped river, promote only if both "
             "the A score and the ponding fraction meet their minimums.",
        selection="Prefer candidates with no fewer correct decisions in any Indian fold and at least one urban flood added. "
                  "Maximize extra floods caught in urban folds, then across India, then minimize extra false alarms. "
                  "Prefer higher minimum A score and higher ponding fraction in a tie. If none meets the guard, "
                  "score a single exploratory candidate by the smallest worst-fold accuracy loss before the other "
                  "tie-breaks, prioritizing candidates with at least one flood added in India.",
        folds=points.groupby("region", sort=False).size().to_dict(), urban_folds=list(URBAN),
        score_grid=list(score_grid), ponding_grid=list(MIN_FRACTIONS), tested_candidates=len(trials),
        feasible_candidates=len(feasible), selected=selected,
        inputs={str(path.relative_to(WORK)): sha for path, sha in checks.items()},
    )
    write_json(settings, run / RULE.name)
    print("India-only lock.", f"{len(feasible)} of {len(trials)} proposed rules qualify.", flush=True)
    print(selected, flush=True)


def sao_paulo(scored, coords, path):
    previous = pd.read_csv(REFERENCE_POINTS, index_col="rid", float_precision="round_trip")
    np.testing.assert_array_equal(previous[["flood", "A_call"]], scored[["flood", "A_call"]])
    np.testing.assert_allclose(previous.distance_to_mapped_river_m, scored.distance_to_river, rtol=0, atol=1e-10)
    np.testing.assert_allclose(previous[["lon", "lat"]], coords, rtol=0, atol=1e-12)
    far = scored.distance_to_river.gt(FAR_M)
    assert scored.loc[far, "flood"].value_counts().to_dict() == {0: 94, 1: 38}
    assert int(scored.loc[far & scored.flood.eq(1), "A_call"].sum()) == 8
    rows = []
    for is_far, frame in scored.groupby(far):
        for name in NAMES:
            extra = frame[name + "_call"].gt(frame.A_call)
            rows.append(dict(group=">1 km" if is_far else "≤1 km",
                             newly_caught=int((extra & frame.flood.eq(1)).sum()),
                             new_false_alarms=int((extra & frame.flood.eq(0)).sum()), **record(frame, name)))
    write_csv(pd.DataFrame(rows), path)


def score(run=HERE):
    out, subgroup = OUT, SUBGROUP
    if run == LOWER_RUN:
        out = OUT.with_name(OUT.name.replace("ponding_", "ponding_lower_floor_", 1))
        subgroup = SUBGROUP.with_name(SUBGROUP.name.replace("ponding_", "ponding_lower_floor_", 1))
    lock = json.loads((run / RULE.name).read_text())
    assert all(digest(WORK / path) == expected for path, expected in lock["inputs"].items())
    selected = lock["selected"]
    archive = pd.read_csv(REFERENCE_SCORES, float_precision="round_trip").query("model == 'A'").set_index("site")
    tables = []
    for site in SITES:
        points, coords = external(site)
        if selected["enabled"]:
            points, _ = load_feature(site, points, coords, selected["minimum_a_score"], run)
        else:
            points[FRACTION] = np.nan
        scored = decisions(points, selected)
        assert scored.loc[scored.ponding_promoted, "distance_to_river"].gt(FAR_M).all()
        results = pd.DataFrame([dict(site=site, **record(scored, name)) for name in NAMES])
        keys = list(metrics(scored.flood.to_numpy(), scored.A_score.to_numpy(), CUTOFF))
        np.testing.assert_allclose(results.loc[results.model.eq("A"), keys].iloc[0].to_numpy(float),
                                   archive.loc[site, keys].to_numpy(float), rtol=0, atol=1e-12)
        verify_metrics(results, scored, {name: {"cutoff": CUTOFF} for name in NAMES})
        if site == "sao_paulo":
            sao_paulo(scored, coords, subgroup)
        scored.index.name = "rid"
        write_csv(scored, run / f"{site}_predictions.csv.gz", index=True)
        tables.append(results)
    result = pd.concat(tables, ignore_index=True)
    assert len(result) == 8 and not result.duplicated(["site", "model"]).any()
    write_csv(result, out)
    print(result.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "f1", "recall"]].mean().to_string())
    print(pd.read_csv(subgroup).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    parser.add_argument("--lower-floor", action="store_true")
    args = parser.parse_args()
    {"lock": lock, "score": score}[args.stage](LOWER_RUN if args.lower_floor else HERE)
