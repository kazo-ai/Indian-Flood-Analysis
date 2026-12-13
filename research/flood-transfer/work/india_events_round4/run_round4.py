"""Compare the next India-only training expansion with the 63,186-row model."""
import argparse
from functools import partial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROUND2 = WORK / "more_india_events"
ROUND3 = WORK / "india_events_round3"
RESULTS = HERE / "results"
BUFFERED_RESULTS = HERE / "sylhet_buffered_results"
# These are the only events within 50 km of the fixed Sylhet test locations.
SYLHET_BUFFER_EXCLUSIONS = ("barak_2022", "tripura_2024")
sys.path.insert(0, str(ROUND2))
from run_more import external, new_data, train


def load_round4(results, excluded_events, *, write_roster=True):
    x, labels, inputs, _, _ = new_data(write_roster=False)
    x, labels, inputs, _, _ = new_data(
        prior_data=(x, labels, inputs), samples=ROUND3 / "samples", write_roster=False)
    assert len(labels) == 63186
    return new_data(prior_data=(x, labels, inputs), samples=HERE / "samples", results=results,
                    excluded_events=excluded_events, write_roster=write_roster)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    parser.add_argument("--sylhet-buffer", action="store_true", help="Omit both events within 50 km of Sylhet.")
    args = parser.parse_args()
    results = BUFFERED_RESULTS if args.sylhet_buffer else RESULTS
    results.mkdir(exist_ok=True)
    common = dict(reference=ROUND3 / "results", reference_key="more", results=results)
    if args.stage == "lock":
        excluded_events = SYLHET_BUFFER_EXCLUSIONS if args.sylhet_buffer else ()
        load = partial(load_round4, results, excluded_events)
        train(data_loader=load, core_and_new_holdouts_only=True,
              extra_fold_exclusions=None if args.sylhet_buffer else {"Assam": ["Barak Valley"]}, **common)
    else:
        external(**common)
