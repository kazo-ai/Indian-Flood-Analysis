"""Lock an India-only 150,000-sample Extra Trees model and score four sites."""
import argparse
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BASELINE = WORK / "india_events_100k/results"
SAMPLES = HERE / "samples"
RESULTS = HERE / "results"
BASELINE_ROWS = 100_000
TARGET_ROWS = 150_000
EVENT_PLAN = RESULTS / "event_plan.csv"
sys.path.insert(0, str(BASELINE.parent))
from run_100k import load_100k
from run_more import GROUPS, external, load_features, new_data, train


def plan_events():
    tables = [pd.read_csv(SAMPLES / f"{kind}_candidates.csv").assign(label_source=kind)
              for kind in ("radar", "radar_reserve", "archive")]
    candidates = pd.concat(tables, ignore_index=True).drop_duplicates("event", keep="last")
    candidates.to_csv(SAMPLES / "candidate_selection.csv", index=False)
    available = {}
    for event in candidates.loc[candidates.selection.eq("selected"), "event"]:
        predictors = load_features(event, SAMPLES)[GROUPS[15]]
        labels = pd.read_csv(SAMPLES / f"{event}_labels.csv", index_col="rid")
        assert predictors.index.equals(labels.index)
        counts = labels.loc[predictors.notna().all(axis=1), "flooded"].value_counts().reindex([0, 1], fill_value=0)
        available[event] = int(counts.min())

    qualified = {event: count for event, count in available.items() if count >= 300}
    # The 2007 and 2020 inventories cover the same Lohit floodplain.
    overlap = {event: qualified[event] for event in ("lohit_2007", "tinsukia_2020") if event in qualified}
    if len(overlap) == 2:
        del qualified[min(overlap, key=overlap.get)]
    remaining = (TARGET_ROWS - BASELINE_ROWS) // 2
    if sum(qualified.values()) < remaining:
        raise ValueError(f"Need {remaining:,} new complete class pairs. Available: {qualified}")

    caps = {}
    for index, event in enumerate(sorted(qualified, key=qualified.get)):
        caps[event] = min(qualified[event], remaining // (len(qualified) - index))
        remaining -= caps[event]
    assert remaining == 0 and min(caps.values()) >= 300
    result = candidates.assign(complete_pairs=candidates.event.map(available),
                               retained_rows=candidates.event.map(caps).fillna(0).astype(int) * 2)
    result.to_csv(EVENT_PLAN, index=False)
    print(result[["event", "label_source", "selection", "complete_pairs", "retained_rows"]].to_string(index=False),
          flush=True)


def load_150k(*, write_roster=True):
    old_x, old_labels, paths, _, _ = load_100k(write_roster=False)
    assert len(old_labels) == BASELINE_ROWS
    plan = pd.read_csv(EVENT_PLAN)
    used = plan.loc[plan.retained_rows.gt(0)]
    paths.append(EVENT_PLAN)
    caps = dict(zip(used.event, used.retained_rows // 2))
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
        train(data_loader=load_150k, cutoff_holdouts_only=True,
              extra_fold_exclusions={"Assam": ["Barak Valley", "Upper Brahmaputra–Majuli", "Lohit–Tinsukia", "Lohit–Sadiya"],
                                     "Bihar": ["Ganga–Bhagalpur", "Ganga–Buxar", "Kosi–Supaul"],
                                     "Kerala": ["Chaliyar–Nilambur"]}, **common)
    else:
        external(**common)
