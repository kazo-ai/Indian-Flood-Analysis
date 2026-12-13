"""Shared roster and checksummed predictor tables for the D/E/F experiment."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ABC = HERE.parent / "india_abc_150k"
sys.path.insert(0, str(ABC))
from fit import BASE, EXTRA, NEW, PRIOR, WORK, digest, sample_file
from locations import locations, SITES
from sample_rivers import coordinate_digest, save_csv

ROSTERS = ("india", *SITES)
SOIL = "saturated_conductivity_topsoil_cm_day"
WATER = "permanent_water_distance_m"
DENSITY = "drainage_density_2km"
RAIN = "relative_extreme_rain"
FILES = {"soil": SOIL, "water": WATER, "density_scaled": DENSITY, "rain": RAIN}
SAMPLERS = {key: partial(sample_file, directory=HERE / key, columns=[name])
            for key, name in FILES.items()}


def save_layer(site, key, points, series, metadata):
    assert series.index.equals(points.index) and series.notna().any()
    assert np.isfinite(series.dropna()).all()
    data = series.to_frame(FILES[key])
    data.index.name = "rid"
    path = HERE / key / f"{site}.csv"
    save_csv(data, path)
    meta = dict(metadata, columns=list(data), rows=len(data), missing=data.isna().sum().to_dict(),
                feature_sha256=digest(path), coordinate_sha256=coordinate_digest(points))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(site, key, len(data), "missing", series.isna().sum(), "range", series.min(), series.max(), flush=True)
