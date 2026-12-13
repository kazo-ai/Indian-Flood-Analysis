"""Build new urban labels from mapped or corroborated event observations."""
import argparse
from hashlib import file_digest
import json

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.ndimage import distance_transform_edt, map_coordinates

from cohorts import EVENTS, HERE, PREVIOUS, PROJECT, REPORTS, SAMPLES, SOURCE

MAJOR_MAP = {"delhi_2023_checked": "delhi13", "ahmedabad_2024_checked": "ahmedabad"}
LIMIT = 1200


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def grid_coordinates(meta, shape):
    dx, _, west, _, dy, north = meta["transform"]
    r, c = np.indices(shape)
    return west + (c + 0.5) * dx, north + (r + 0.5) * dy


def view(name, lon, lat, dx, dy):
    path = SOURCE / f"{name}_map.json"
    measure = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as saved:
        mask = saved["colored"]
    latlon = np.array(measure["gps"], float).reshape(-1, 2)
    local = np.array(measure["local"], float).reshape(-1, 2)
    crs = CRS.from_wkt(measure["projection"])
    trans = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = trans.transform(latlon[:, 1], latlon[:, 0])
    control = np.column_stack([x, y, np.ones(len(x))])
    coeffs = np.linalg.lstsq(control, local, rcond=None)[0]
    assert np.abs(control @ coeffs - local).max() < .003
    height, width = mask.shape
    # PDF viewport unit coordinates can have either vertical orientation.
    mirror_x = np.corrcoef(local[:, 0], latlon[:, 1])[0, 1] < 0
    mirror_y = np.corrcoef(local[:, 1], latlon[:, 0])[0, 1] > 0

    def rc(xlon, xlat):
        xx, yy = trans.transform(xlon, xlat)
        q = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ coeffs
        u, v = q[..., 0], q[..., 1]
        col = ((1 - u) if mirror_x else u) * width - .5
        row = ((1 - v) if mirror_y else v) * height - .5
        return row, col

    row, col = rc(lon, lat)
    covered = (row >= 1) & (row < height - 2) & (col >= 1) & (col < width - 2)
    checks = []
    for off_y in (-.30, 0, .30):
        for off_x in (-.30, 0, .30):
            yy, xx = rc(lon + off_x * dx, lat + off_y * dy)
            checks.append(map_coordinates(mask, np.array([yy, xx]), order=0, mode="constant", cval=0))
    fraction = np.mean(checks, axis=0)
    pm_y = 111195.08 * np.ptp(latlon[:, 0]) / height
    pm_x = 111195.08 * np.cos(np.deg2rad(latlon[:, 0].mean())) * np.ptp(latlon[:, 1]) / width
    distances = distance_transform_edt(~mask, sampling=[pm_y, pm_x])
    near = map_coordinates(distances, np.array([row, col]), order=1, mode="constant", cval=0)
    return covered, fraction, near, [path, path.with_suffix(".npz")]


def radar(key):
    receipt = SOURCE / f"{key}.json"
    raster = receipt.with_suffix(".npz")
    land = SOURCE / f"{key}_land.npz"
    meta = json.loads(receipt.read_text())
    with np.load(raster) as f, np.load(land) as c:
        urban, persistent = c["urban_fraction"], c["persistent"]
        valid, wet, dry = (f[k] for k in ("valid_fraction", "new_water_fraction", "dry_fraction"))
        inside = f["in_india"] == 1
    okay = (valid >= .8) & (urban >= .12) & (persistent == 0) & inside
    return meta, okay & (wet >= .45), okay & (dry >= .80) & (wet <= .05), urban, [receipt, raster, land]


def chennai():
    optical = PREVIOUS / "source/chennai_2023_urban_optical.npz"
    meta = json.loads(optical.with_suffix(".json").read_text())
    with np.load(optical) as data:
        valid, dry, urban, persistent = [data[k] for k in ("valid_fraction", "dry_fraction", "urban_fraction", "persistent")]
    lon, lat = grid_coordinates(meta, valid.shape)
    covered, fraction, near, inputs = view("chennai", lon, lat, *[meta["transform"][i] for i in (0, 4)])
    included = covered & (urban >= .12) & (persistent == 0)
    stable = (valid >= .80) & (dry >= .80)
    wet = included & (fraction >= .45) & ~stable
    clear_dry = included & stable & (near > 180)
    definition = "Flooded in the 7 December RISAT-derived NRSC map, using red map pixels. "
    definition += "Dry controls observed in clear 6 December Sentinel-2 pixels and at least 180 m from mapped flooding."
    return meta, wet, clear_dry, urban, definition, [optical, optical.with_suffix(".json"), *inputs]


def intersect_optical(key, meta, wet, dry):
    optical = SOURCE / f"{key}_optical.npz"
    if not optical.is_file():
        return wet & False, dry & False, []
    receipt = optical.with_suffix(".json")
    alt = json.loads(receipt.read_text())
    lon, lat = grid_coordinates(meta, wet.shape)
    dx, _, west, _, dy, north = alt["transform"]
    rr, cc = (lat - north) / dy - .5, (lon - west) / dx - .5
    with np.load(optical) as f:
        flags = [map_coordinates(f[k], np.stack([rr, cc]), order=0, mode="constant", cval=0)
                 for k in ("valid_fraction", "flood_fraction", "dry_fraction")]
    ok, looks_wet, looks_dry = flags
    return wet & (ok >= .8) & (looks_wet >= .30), dry & (ok >= .8) & (looks_dry >= .75), [optical, receipt]


def evidence(key):
    if key == "chennai_2023_checked":
        return chennai()
    meta, wet, dry, urban, sources = radar(key)
    if key in MAJOR_MAP:
        lon, lat = grid_coordinates(meta, wet.shape)
        covered, fraction, near, map_sources = view(MAJOR_MAP[key], lon, lat, *[meta["transform"][i] for i in (0, 4)])
        wet = wet & covered & ((fraction >= .15) | (near <= 70))
        dry = dry & covered & (near > 180)
        sources.extend(map_sources)
        definition = "Sentinel-1 flood signal corroborated by NRSC map within one grid cell plus georeferencing tolerance. "
        definition += "Stable dry radar returns outside a 180-metre map buffer."
    elif key == "patna_2019_checked":
        second, wet_second, dry_second, _, files = radar(key + "_second")
        assert second["transform"] == meta["transform"]
        assert second["relative_orbit"] != meta["relative_orbit"]
        wet &= wet_second
        dry &= dry_second
        sources.extend(files)
        definition = "Both same-storm Sentinel-1 tracks agree on new standing water or stable dry land."
    else:
        wet, dry, other = intersect_optical(key, meta, wet, dry)
        sources.extend(other)
        definition = "Same-event Sentinel-1 and clear Sentinel-2 agree on inundation or dry land."
    return meta, wet, dry, urban, definition, sources


def prepare(key):
    meta, wet, dry, urban, rule, files = evidence(key)
    distance = distance_transform_edt(~wet, sampling=(60, 60 * np.cos(np.deg2rad(np.mean(EVENTS[key][1][1::2])))))
    dry = dry & ~wet & (distance >= 180) & (distance <= 1600)
    rng = np.random.default_rng(42)
    w, d = [], []
    for low, high in ((.12, .30), (.30, .50), (.50, .70), (.70, 1.01)):
        region = (urban >= low) & (urban < high)
        floods, controls = np.flatnonzero(region & wet), np.flatnonzero(region & dry)
        size = min(len(floods), len(controls))
        w.extend(rng.choice(floods, size, replace=False))
        d.extend(rng.choice(controls, size, replace=False))
    selected = rng.choice(len(w), min(LIMIT, len(w)), replace=False)
    summary = dict(event=key, city=EVENTS[key][0], potential_floods=int(wet.sum()), potential_dry=int(dry.sum()),
                   matched_per_class=len(selected), selected=len(selected) >= 25,
                   verification=rule, report_url=REPORTS[key])
    print(summary, flush=True)
    if summary["selected"]:
        pos = np.asarray(w)[selected]
        neg = np.asarray(d)[selected]
        row, col = np.unravel_index(np.r_[neg, pos], wet.shape)
        lon, lat = grid_coordinates(meta, wet.shape)
        data = pd.DataFrame(dict(lon=lon[row, col], lat=lat[row, col], event=key,
                                 region=EVENTS[key][0], flooded=np.repeat([0, 1], len(selected)),
                                 urban_fraction=urban[row, col], source_row=row, source_col=col))
        data = data.sort_values(["source_row", "source_col"]).reset_index(drop=True)
        assert not data[["lon", "lat"]].duplicated().any()
        data.index.name = "rid"
        path = SAMPLES / f"{key}_labels.csv"
        data.to_csv(path)
        receipt = dict(summary, primary_observation=meta, label_sha256=digest(path),
                       evidence={str(f.relative_to(HERE.parent)): digest(f) for f in files})
        path.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "features"))
    if parser.parse_args().stage == "prepare":
        out = [prepare(key) for key in EVENTS]
        pd.DataFrame(out).to_csv(HERE / "results/cohort_audit.csv", index=False)
    else:
        from urban_existing import main
        from sample_features import sample_event_features

        rosters = {key: pd.read_csv(p, index_col="rid") for key in EVENTS if (p := SAMPLES / f"{key}_labels.csv").exists()}
        sample_event_features(list(rosters), SAMPLES, workers=6, project=PROJECT)
        main(rosters=rosters, samples=SAMPLES, cached=HERE / "existing")
