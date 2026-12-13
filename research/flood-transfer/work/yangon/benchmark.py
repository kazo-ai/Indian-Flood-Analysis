import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "supplement.docx"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
NUMERIC_HEADER = ["rainfall_mm", "elevation_m", "slope_percent", "distance_to_river_decimal_degrees"]

def extract_table():
    """Read the published table in its original order and preserve printed precision."""
    with ZipFile(SOURCE) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
    table = document.find("w:body/w:tbl", NS)
    rows = [
        ["".join(node.text or "" for node in cell.findall(".//w:t", NS)).strip()
         for cell in row.findall("w:tc", NS)]
        for row in table.findall("w:tr", NS)
    ]
    assert rows[0][0].startswith("Table S1.")
    assert rows[1] == [
        "ID", "Location", "Rainfall(mm)", "Elevation(m)", "Slope (%)",
        "Distance to river (decimal degrees)", "LULC", "Flood condition (binary)",
    ]
    data = []
    for sample_id, location, *values, land_cover, label in rows[2:]:
        latitude, longitude = (value.strip() for value in location.split(","))
        data.append([sample_id, latitude, longitude, *values, land_cover, label])
    assert [int(row[0]) for row in data] == list(range(1, 251))
    assert {row[-1] for row in data} == {"Flood", "Non-Flood"}
    assert len({tuple(float(coord) for coord in row[1:3]) for row in data}) == len(data)
    return data

def model_preprocessor():
    return ColumnTransformer([
        ("continuous", "passthrough", [0, 1, 2, 3]),
        ("land_cover", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [4]),
    ])

def main():
    data = extract_table()
    x = np.array([row[3:8] for row in data], dtype=object)
    x[:, :4] = x[:, :4].astype(float)
    assert np.isfinite(x[:, :4].astype(float)).all()
    y = np.array([int(row[-1] == "Flood") for row in data])
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(x, y))
    assert sorted(np.concatenate([test for _, test in folds]).tolist()) == list(range(250))
    models = {
        "Random Forest (Mone et al. settings)": Pipeline([
            ("encode", model_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=100, max_depth=20, max_features="sqrt",
                min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
        "Extra Trees (India M21 mapping settings)": Pipeline([
            ("encode", model_preprocessor()),
            ("impute", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
    }
    results = []
    predictions = []
    split_ids = np.zeros(len(data), dtype=int)
    for fold, (train, test) in enumerate(folds, start=1):
        assert not set(train).intersection(test)
        split_ids[test] = fold
        for name, estimator in models.items():
            model = clone(estimator).fit(x[train], y[train])
            prob = model.predict_proba(x[test])[:, 1]
            pred = model.predict(x[test])
            accuracy = accuracy_score(y[test], pred)
            auc = roc_auc_score(y[test], prob)
            f1 = f1_score(y[test], pred)
            results.append([fold, name, len(train), len(test), int(y[test].sum()), accuracy, auc, f1])
            predictions.extend(
                [index + 1, fold, name, int(y[index]), int(guess), float(score)]
                for index, guess, score in zip(test, pred, prob)
            )
    for name in models:
        rows = [row[5:] for row in results if row[1] == name]
        print(name, "mean", np.mean(rows, axis=0), "sd", np.std(rows, axis=0, ddof=1))
    print("class and land-cover counts", Counter(row[-1] for row in data), Counter(row[-2] for row in data))
    print("scikit-learn", sklearn.__version__, "source SHA-256", hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    payloads = {
        "yangon_table_s1.csv": (
            ["id", "latitude_deg", "longitude_deg", *NUMERIC_HEADER, "land_cover", "flood_condition", "test_fold_seed_42"],
            [row + [int(fold)] for row, fold in zip(data, split_ids)],
        ),
        "yangon_fold_scores.csv": (
            ["fold", "model", "train_rows", "test_rows", "test_flood_rows", "accuracy", "roc_auc", "f1_flood"],
            results,
        ),
        "yangon_held_out_predictions.csv": (
            ["id", "fold", "model", "flood_label", "flood_prediction", "flood_score"],
            predictions,
        ),
    }
    for filename, (header, rows) in payloads.items():
        with (ROOT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
