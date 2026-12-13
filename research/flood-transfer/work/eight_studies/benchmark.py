from __future__ import annotations

import gzip
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn import __version__
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"
INDIA = ROOT.parent / "repo/data/processed/flood_dataset.csv"
METRICS = ["accuracy", "roc_auc", "f1_flood"]
JOBS = 6


def make_et():
    return ExtraTreesClassifier(
        n_estimators=400, max_features="sqrt", min_samples_leaf=1,
        class_weight="balanced", random_state=42, n_jobs=JOBS,
    )


def make_rf(*, n_estimators=400, max_depth=None):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        max_features="sqrt", random_state=42, n_jobs=JOBS,
    )


def fresh(name, data, splits, preprocessor, model_factory):
    predictions, folds = [], []
    x, y = data
    for fold, (train, test) in enumerate(splits, 1):
        model = make_pipeline(preprocessor(), model_factory(fold))
        model.fit(x.iloc[train], y[train])
        p = model.predict_proba(x.iloc[test])[:, 1]
        scores = metrics(y[test], p)
        print(name, fold, len(train), len(test), scores, flush=True)
        folds.append([name, fold, len(train), len(test), int(y[test].sum()), *scores])
        predictions.append(pd.DataFrame(
            {"test": name, "fold": fold, "row": test, "y": y[test], "p": p}
        ))
    return folds, predictions


def metrics(y, probability):
    prediction = probability > 0.5  # model.predict assigns exact ties to class 0
    return accuracy_score(y, prediction), roc_auc_score(y, probability), f1_score(y, prediction)


def sample_skadi(lon, lat, tile_dir):
    from pyproj import Geod

    z = np.full(len(lon), np.nan)
    slopes = z.copy()
    tiles = np.column_stack((np.floor(lat), np.floor(lon))).astype(int)
    geod = Geod(ellps="WGS84")
    for south, west in np.unique(tiles, axis=0):
        mask = (tiles[:, 0] == south) & (tiles[:, 1] == west)
        tile = tile_dir / f"N{south:02}E{west:03}.hgt.gz"
        with gzip.open(tile, "rb") as stream:
            data = np.frombuffer(stream.read(), dtype=">i2")
        side = int(np.sqrt(data.size))
        assert data.size == side * side and side == 3601, tile.name
        data = data.reshape(side, side)
        step = 1 / (side - 1)
        rows = np.rint((south + 1 - lat[mask]) / step).astype(int)
        cols = np.rint((lon[mask] - west) / step).astype(int)
        assert 0 < min(rows.min(), cols.min()) and max(rows.max(), cols.max()) < side - 1
        center = data[rows, cols].astype(float)
        east = data[rows, cols + 1].astype(float)
        west_z = data[rows, cols - 1].astype(float)
        north = data[rows - 1, cols].astype(float)
        south_z = data[rows + 1, cols].astype(float)
        assert min(a.min() for a in [center, east, west_z, north, south_z]) > -32768
        x, y = lon[mask], lat[mask]
        dx = geod.inv(x - step, y, x + step, y)[2]
        dy = geod.inv(x, y - step, x, y + step)[2]
        z[mask] = center
        slopes[mask] = np.degrees(np.arctan(np.hypot((east - west_z) / dx, (north - south_z) / dy)))
    assert np.isfinite(z).all() and np.isfinite(slopes).all()
    return pd.DataFrame(dict(elevation=z, slope=slopes))


def numeric():
    return SimpleImputer(strategy="median")


def cross_region(name, x, y, columns, results, test_parts=None):
    source = pd.read_csv(INDIA, usecols=columns + ["event", "flooded"])
    train = make_pipeline(numeric(), make_et())
    train.fit(source[columns], source.flooded)
    p = train.predict_proba(x[columns])[:, 1]
    scores = metrics(y, p)
    tag = f"India to {name}"
    print(tag, scores, flush=True)
    rows, preds = results
    rows.append([tag, 0, len(source), len(x), int(y.sum()), *scores])
    preds.append(pd.DataFrame({"test": tag, "fold": 0, "row": np.arange(len(x)), "y": y, "p": p}))
    if test_parts is not None:
        for fold, indices in enumerate(test_parts, 1):
            rows.append([tag + " by target fold", fold, len(source), len(indices), int(y[indices].sum()), *metrics(y[indices], p[indices])])
    event_splits = list(LeaveOneGroupOut().split(source, source.flooded, source.event))
    row, pred = fresh(f"India event CV for {name}", (source[columns], source.flooded.to_numpy()),
                      event_splits, numeric, lambda _: make_et())
    rows.extend(row)
    preds.extend(pred)


def run_many(results, tag, x, y, splits, pre, estimators):
    for label, factory in estimators:
        folds, predictions = fresh(f"{tag} {label}", (x, y), splits, pre, factory)
        results[0].extend(folds)
        results[1].extend(predictions)


def laos(results):
    from pyproj import Transformer

    with ZipFile(next((ROOT / "laos").rglob("Binary Data.zip"))) as z:
        points = pd.read_csv(io.BytesIO(z.read("Binary/flood5_1.csv")))
    y = points.flood.to_numpy()
    assert len(points) == 388 and not points.duplicated(["East", "North"]).any()
    assert list(np.bincount(y)) == [194, 194] and not points.isna().any().any()
    all_x = points.drop(columns=["East", "North", "flood"])
    nominal = ["aspect", "curvature", "Lulc", "Soil"]

    def encode():
        return ColumnTransformer(
            [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal)],
            remainder="passthrough",
        )

    random = list(StratifiedKFold(5, shuffle=True, random_state=42).split(all_x, y))
    blocks = ((points.East // 20_000) * 1_000 + points.North // 20_000).to_numpy()
    spatial = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(all_x, y, blocks))
    assert all(len(np.unique(y[test])) == 2 and not np.intersect1d(blocks[train], blocks[test]).size
               for train, test in spatial)
    both = [("ET", lambda _: make_et()), ("RF", lambda _: make_rf())]
    for name, folds in [("random", random), ("spatial", spatial)]:
        run_many(results, f"Laos 11 factors {name}", all_x, y, folds, encode, both)

    lon, lat = Transformer.from_crs(32648, 4326, always_xy=True).transform(
        points.East.to_numpy(), points.North.to_numpy()
    )
    terrain = sample_skadi(lon, lat, ROOT / "laos_terrain")
    print("Laos elevation/slope range", terrain.min().to_dict(), terrain.max().to_dict(), flush=True)
    frame = points.join(terrain.add_suffix("_reconstructed"))
    frame.to_csv(ROOT / "laos_analysis_rows.csv", index=False)
    for name, folds in [("random", random), ("spatial", spatial)]:
        run_many(results, f"Laos 2 terrain {name}", terrain, y, folds, numeric, both)
    cross_region("Laos", terrain, y, list(terrain), results, [test for _, test in random])


def korea(results):
    factor_names = [
        "Deepsoil_texture", "Fault", "Forest_DNST_CD", "Landuse", "Lithology",
        "LSFactor", "Slope", "Soildepth", "Soil_darin", "Topographic_Wetness_Index",
        "Topography", "Wind_Exposition",
    ]
    with ZipFile(DOWNLOADS / "Yeoju_reproducibility.zip") as z:
        x = pd.DataFrame(np.load(io.BytesIO(z.read("features_r0.npy"))), columns=factor_names)
        labels = np.full(len(x), -1, dtype=int)
        ids = np.full(len(x), -1, dtype=int)
        partitions = np.full(len(x), -1, dtype=int)
        records = json.loads(z.read("original_records/fold_records/foldinfo_RF_r0.json"))
        grid = np.load(io.BytesIO(z.read("grid_labels.npz")))
        for fold in range(5):
            prefix = f"gnn_sensitivity/GraphSAGE_K8_Euclidean_integer_f{fold}.npz"
            archived = np.load(io.BytesIO(z.read(prefix)))
            ii = archived["index"]
            assert (partitions[ii] == -1).all() and len(ii) == records[fold]["n_test"]
            partitions[ii], labels[ii], ids[ii] = fold, archived["y"], archived["cell_id"]
        assert min(partitions) == 0 and len(np.unique(ids)) == len(x)
        lookup = np.searchsorted(grid["cell_id"], ids)
        assert np.array_equal(grid["cell_id"][lookup], ids)
        assert np.array_equal(grid["y"][lookup], labels)
        assert np.array_equal(np.bincount(labels), [154077, 154077])
        md = json.loads(z.read("raster_metadata.json"))[0]

    row, col = np.divmod(ids, md["width"])
    xy = np.column_stack((col, row)) * 10
    folds = []
    for k, rec in enumerate(records):
        test = np.where(partitions == k)[0]
        d = cKDTree(xy[test]).query(xy, workers=4)[0]
        train = np.where((partitions != k) & (d >= 1750))[0]
        assert len(train) == rec["n_train"], (k, len(train), rec["n_train"])
        folds.append((train, test))

    all_models = [
        ("RF", lambda fold: make_rf(n_estimators=300, max_depth=records[fold-1]["config"]["max_depth"])),
        ("ET", lambda _: make_et()),
    ]
    matched = x[["Slope"]].rename(columns={"Slope": "slope"})
    print("Yeoju missing predictor values", x.isna().sum().to_dict(), flush=True)
    run_many(results, "Yeoju 1 slope buffered", matched, labels, folds, numeric, all_models)
    cross_region("Yeoju", matched, labels, ["slope"], results, [test for _, test in folds])
    # The author implementation treats category codes as numeric.
    run_many(results, "Yeoju 12 factors buffered", x, labels, folds, numeric, all_models)


if __name__ == "__main__":
    assert __version__ == "1.8.0", __version__
    tag = sys.argv[1]
    result = ([], [])
    {"laos": laos, "yeoju": korea}[tag](result)
    scores = pd.DataFrame(result[0], columns=["test", "fold", "n_train", "n_test", "n_flood", *METRICS])
    scores.to_csv(ROOT / f"{tag}_scores.csv", index=False)
    pd.concat(result[1]).to_csv(ROOT / f"{tag}_predictions.csv.gz", index=False)
    print(scores.groupby("test", sort=False)[METRICS].mean().round(5).to_string(), flush=True)
