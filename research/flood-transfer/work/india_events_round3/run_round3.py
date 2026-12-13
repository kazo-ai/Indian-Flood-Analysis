"""Compare a third India-only expansion with the previous 46,988-row fit."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "more_india_events"
RESULTS = HERE / "results"
sys.path.insert(0, str(PREVIOUS))
from run_more import external, new_data, train


def load_round3():
    x, labels, inputs, _, _ = new_data(write_roster=False)
    assert len(labels) == 46988
    return new_data(prior_data=(x, labels, inputs), samples=HERE / "samples", results=RESULTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "score"])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    common = dict(reference=PREVIOUS / "results", reference_key="more", results=RESULTS)
    if args.stage == "lock":
        train(data_loader=load_round3, core_and_new_holdouts_only=True, **common)
    else:
        external(**common)
