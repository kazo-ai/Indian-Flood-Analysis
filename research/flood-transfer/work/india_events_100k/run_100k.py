"""Freeze a 100,000-row India Extra Trees model before external scoring."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BASELINE = WORK / "india_events_round4" / "results"
SAMPLES = HERE / "samples"
RESULTS = HERE / "results"
BASELINE_ROWS = 81_922
TARGET_ROWS = 100_000
EVENT_PLAN = RESULTS / "event_plan.csv"
sys.path.insert(0, str(BASELINE.parent))
from run_round4 import load_round4
from run_more import GROUPS, PER_CLASS, external, load_features, new_data, train


def plan_events():
    candidates = pd.read_csv(SAMPLES / "candidate_selection.csv")
    eligible = candidates.loc[candidates.selection.eq("selected"), "event"]
    available = {}
    for event in eligible:
        x = load_features(event, SAMPLES)[GROUPS[15]]
        labels = pd.read_csv(SAMPLES / f"{event}_labels.csv", index_col="rid")
        assert x.index.equals(labels.index)
        counts = labels.loc[x.notna().all(axis=1), "flooded"].value_counts().reindex([0, 1], fill_value=0)
        available[event] = min(PER_CLASS, int(counts.min()))

    remaining = (TARGET_ROWS - BASELINE_ROWS) // 2
    qualified = [event for event, capacity in available.items() if capacity >= 300]
    choices = (subset for size in range(8, 5, -1) for subset in combinations(qualified, size)
               if sum(available[event] for event in subset) >= remaining)
    cohort = next(choices, ())
    if not cohort:
        raise ValueError(f"Cannot reach {TARGET_ROWS:,} rows with 6–8 events. Usable pairs by event: {available}")

    caps = {}
    for index, event in enumerate(sorted(cohort, key=available.get)):
        caps[event] = min(available[event], remaining // (len(cohort) - index))
        remaining -= caps[event]
    assert remaining == 0 and min(caps.values()) >= 300 and 6 <= len(caps) <= 8
    result = candidates.assign(complete_pairs_after_cap=candidates.event.map(available),
                               retained_rows=candidates.event.map(caps).fillna(0).astype(int) * 2)
    result.to_csv(EVENT_PLAN, index=False)
    print(result.to_string(index=False), flush=True)


def load_100k(*, write_roster=True):
    old_x, old_labels, paths, _, _ = load_round4(BASELINE, (), write_roster=False)
    assert len(old_labels) == BASELINE_ROWS
    plan = pd.read_csv(EVENT_PLAN)
    used = plan[plan.retained_rows.gt(0)]
    caps = dict(zip(used.event, used.retained_rows // 2))
    paths.append(EVENT_PLAN)
    data = new_data(prior_data=(old_x, old_labels, paths), samples=SAMPLES, results=RESULTS,
                    event_caps=caps, write_roster=write_roster)
    assert len(data[1]) == TARGET_ROWS and len(data[4]) == len(caps)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "lock", "score"])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    common = dict(reference=BASELINE, reference_key="more", results=RESULTS)
    if args.stage == "plan":
        plan_events()
    elif args.stage == "lock":
        train(data_loader=load_100k, core_and_new_holdouts_only=True,
              extra_fold_exclusions={"Assam": ["Barak Valley", "Upper Brahmaputra–Majuli"],
                                     "Bihar": ["Ganga–Bhagalpur"]}, **common)
    else:
        external(**common)
