"""Coordinates in the exact order of the two original evaluation pipelines."""
import sys

from fit import WORK
from sample_rivers import PLACES, points_for_trial

sys.path.insert(0, str(WORK / "eight_external_150k"))
from run_external import PLACES as NEW_SITES, POINTS, NEIGHBORS, get_receipt

SITES = (*PLACES, *NEW_SITES)


def locations(site):
    if site in NEW_SITES:
        return get_receipt(site)[0][["lon", "lat"]]
    return points_for_trial(site)
