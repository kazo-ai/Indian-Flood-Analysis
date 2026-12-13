"""Append the 691 green terrain pairs to A and score the four frozen sites."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
RESULTS = HERE / "a_151382_run"
OUTPUT = WORK.parent / "outputs/india_151382_A_green_pairs_4_sites.csv"
PAIRS = HERE / "matched_india_green_flood_pairs.csv"
SUMMARY = HERE / "pair_summary.json"
NAME = "A_green_pairs"
REGIONS = {"kerala_2018": "Kerala 2018 added pairs", "kerala_2019": "Kerala 2019 added pairs"}

sys.path.insert(0, str(HERE.parent / "wainganga_label_review"))
from refit_a import (BASE, ORIGINAL, compare, digest, estimator, load_150k, lock_india,
                     sample_file, save_csv, sklearn)


def xy(points):
    transform = Transformer.from_crs(4326, 32643, always_xy=True)
    return np.column_stack(transform.transform(points.lon.to_numpy(), points.lat.to_numpy()))


def load_cohort(reference):
    x, labels, sources, _, _ = load_150k(write_roster=False)
    rivers, coords, files = sample_file("india")
    sources.extend(files)
    assert len(x) == len(labels) == 150_000 and x.index.equals(labels.index) and x.index.equals(rivers.index)
    assert all(digest(path) == reference["inputs"][path.relative_to(WORK).as_posix()] for path in sources)
    np.testing.assert_allclose(labels[["lon", "lat"]], coords, rtol=0, atol=1e-12)
    x = x.join(rivers)[BASE].astype(float)

    receipt = json.loads(SUMMARY.read_text())
    extra = pd.read_csv(PAIRS, float_precision="round_trip")
    assert len(extra) == 2 * receipt["pairs"] == 1382 and extra.flooded.value_counts().to_dict() == {0: 691, 1: 691}
    assert extra.groupby(["event", "pair"]).flooded.agg(lambda ys: sorted(ys) == [0, 1]).all()
    assert set(extra.event) == set(REGIONS) and extra.india.eq(1).all()
    assert not extra.duplicated(["lon", "lat"]).any()
    assert np.min(cKDTree(xy(labels)).query(xy(extra))[0]) >= 30
    assert np.isfinite(extra[BASE].to_numpy()).all()
    wet = extra.loc[extra.flooded.eq(1)].set_index(["event", "pair"]).sort_index()
    dry = extra.loc[extra.flooded.eq(0)].set_index(["event", "pair"]).sort_index()
    assert wet.index.equals(dry.index) and wet.index.is_unique
    assert wet.slope.ge(4).all() and wet.hand.ge(5).all() and wet.ndvi.ge(.70).all()
    assert wet.verified_flood.eq(True).all()
    assert dry.sar_stable_dry.ge(.70).all() and dry.sar_new_water.lt(.05).all()
    assert all((wet[column] - dry[column]).abs().le(limit + 1e-9).all()
               for column, limit in receipt["dry_limits"].items())

    new = extra[BASE].astype(float).copy()
    new["distance_to_river"] = new.distance_to_river.clip(upper=5000)
    new.loc[new.slope.eq(0), ["aspect_east", "aspect_north"]] = 0.
    new_labels = extra.assign(region=extra.event.map(REGIONS), is_original=False)[labels.columns]
    x_full = pd.concat([x, new], ignore_index=True)
    labels_full = pd.concat([labels, new_labels], ignore_index=True)
    pd.testing.assert_frame_equal(x, x_full.iloc[:150_000])
    pd.testing.assert_frame_equal(labels, labels_full.iloc[:150_000])
    assert len(x_full) == len(labels_full) == 151_382 and labels_full.flooded.sum() == 75_691
    summary = RESULTS / "cohort_additions.csv"
    save_csv(extra.groupby(["event", "flooded"], as_index=False).size(), summary)
    return x_full, labels_full, [*sources, PAIRS, SUMMARY, summary]


def laos_gap():
    predicted = pd.read_csv(RESULTS / "laos_predictions.csv.gz", index_col="rid", float_precision="round_trip")
    values = pd.read_csv(HERE.parent / "nam_ngum_error_audit/all_inventory_drainage.csv", index_col="rid")
    assert predicted.index.equals(values.index) and predicted.flood.equals(values.flood)
    targeted = values.slope.ge(4) & values.hand.ge(5) & values.ndvi.ge(.70)
    configs = json.loads((RESULTS / "india_cutoff_lock.json").read_text())
    rows = []
    for key, section in (("Target terrain", targeted), ("Other terrain", ~targeted)):
        points = predicted.loc[section]
        y = points.flood.eq(1)
        original = points.A_call.astype(bool)
        refit = points[f"{NAME}_call"].astype(bool)
        common = points[f"{NAME}_score"].gt(configs["original_A"]["cutoff"])
        rows.append(dict(group=key, actual_flood=int(y.sum()), original_caught=int((y & original).sum()),
                         refit_caught=int((y & refit).sum()), refit_caught_at_A_cutoff=int((y & common).sum()),
                         newly_caught=int((y & refit & ~original).sum()), newly_missed=int((y & original & ~refit).sum()),
                         actual_dry=int((~y).sum()), original_false_alarms=int((~y & original).sum()),
                         refit_false_alarms=int((~y & refit).sum())))
    save_csv(pd.DataFrame(rows), RESULTS / "laos_terrain_breakdown.csv")


def main():
    assert sklearn.__version__ == "1.8.0"
    RESULTS.mkdir(exist_ok=True)
    base_path = ORIGINAL / "india_model_lock.json"
    reference = json.loads(base_path.read_text())
    baseline = reference["models"]["add"]
    assert baseline["columns"] == BASE and baseline["cutoff"] == .24
    assert digest(WORK / baseline["model_path"]) == baseline["model_sha256"]
    x, labels, sources = load_cohort(reference)
    y = labels.flooded.to_numpy()
    folds = deepcopy(reference)
    folds["fit_exclusions"]["Kerala"].extend(REGIONS.values())
    assert labels.loc[labels.region.eq("Kerala"), "event"].unique().tolist() == ["kerala_2018"]
    assert labels.event.eq("kerala_2018").eq(labels.region.isin(["Kerala", REGIONS["kerala_2018"]])).all()
    design = dict(original_rows=150_000, added_rows=1382, removed_rows=0, pairs=691,
                  added_pairs_by_event={"kerala_2018": 674, "kerala_2019": 17},
                  validation="Use the original three holdout test rosters. Exclude all new Kerala rows from the Kerala fold's training set.",
                  cohort_selection="Slope at least 4 degrees, HAND at least 5 m, NDVI at least 0.70. Matched dry controls. Laos errors motivated the profile, so the external comparison is exploratory.")
    lock = lock_india(x, labels, y, [*sources, base_path], folds, artifact_dir=RESULTS, name=NAME, design=design)
    model = estimator(15, leaf=1, columns=BASE).fit(x, y)
    compare(model, lock, artifact_dir=RESULTS, model_name=NAME, output=OUTPUT)
    laos_gap()


if __name__ == "__main__":
    main()
