"""Map the three models' error classes on the frozen São Paulo event sample."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd
from pyproj import Geod

from experiment import HERE, LOCK, MODELS, OUT, WORK, digest, write_csv

POINTS = WORK / "eight_external_150k/points"
GRID = WORK / "eight_external_150k/source/sao_paulo_2020.npz"
FIGURE = OUT.parent / "figures/sao_paulo_model_errors.png"
COLORS = {"correct": "#88939A", "missed flood": "#A93318", "false alarm": "#12578D"}


def assemble():
    labels = POINTS / "sao_paulo_labels.csv"
    receipt = json.loads(labels.with_suffix(".json").read_text())
    assert digest(labels) == receipt["coordinate_file_sha256"]
    assert digest(GRID) == receipt["dry_source_sha256"]
    points = pd.read_csv(labels, usecols=["rid", "lon", "lat", "flood"], float_precision="round_trip")
    scores = pd.read_csv(HERE / "sao_paulo_predictions.csv.gz", float_precision="round_trip")
    np.testing.assert_array_equal(points[["rid", "flood"]], scores[["rid", "flood"]])
    points = points.merge(scores.drop(columns="flood"), on="rid", validate="one_to_one")
    features = POINTS / "sao_paulo.csv"
    feature_receipt = json.loads((POINTS / "sao_paulo_features.json").read_text())
    assert digest(features) == feature_receipt["feature_sha256"]
    assert feature_receipt["label_sha256"] == receipt["coordinate_file_sha256"]
    distances = pd.read_csv(features, usecols=["rid", "distance_to_river"])
    np.testing.assert_array_equal(points.rid, distances.rid)
    points["distance_to_mapped_river_m"] = distances.distance_to_river

    table = pd.read_csv(OUT).query("site == 'sao_paulo'").set_index("model")
    for key in MODELS:
        category = np.select(
            [points.flood.gt(points[key + "_call"]), points.flood.lt(points[key + "_call"])],
            ["missed flood", "false alarm"], default="correct",
        )
        points[key + "_error"] = category
        assert (category == "missed flood").sum() == table.loc[key, "missed_flood"]
        assert (category == "false alarm").sum() == table.loc[key, "false_alarms"]
    return points, table


def map_errors(points, table):
    raster = json.loads(GRID.with_suffix(".json").read_text())
    dx, _, west, _, dy, north = raster["transform"]
    h, w = raster["shape"]
    lon = west + dx * (np.arange(w) + .5)
    lat = north + dy * (np.arange(h) + .5)
    with np.load(GRID) as source:
        _, local_basin = np.unique(source["subbasin"], return_inverse=True)
        local_basin = local_basin.reshape((h, w))
    basin_levels = np.arange(0.5, local_basin.max(), 1)
    left, right = points.lon.min() - .016, points.lon.max() + .016
    bottom, top = points.lat.min() - .016, points.lat.max() + .016
    map_aspect = 1 / np.cos(np.deg2rad((top + bottom) / 2))
    lon_formatter = FuncFormatter(lambda x, _: f"{abs(x):.2f}°W")
    lat_formatter = FuncFormatter(lambda y, _: f"{abs(y):.2f}°S")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.65), sharex=True, sharey=True, facecolor="white")
    fig.subplots_adjust(left=.077, right=.977, top=.79, bottom=.24, wspace=.095)
    fig.text(.077, .958, "Flood classification errors in São Paulo", fontsize=22, fontweight="bold",
             color="#132532", va="top")
    fig.text(.077, .892, "10 February 2020  ·  183 reported flood locations and 183 radar-based dry controls",
             fontsize=11.5, color="#465963", va="top")

    weights = json.loads(LOCK.read_text())["blend"]
    labels = ("A", "Original E", f'{weights["percent_A"]}/{weights["percent_E"]} blend')
    geod = Geod(ellps="WGS84")
    for ax, key, label in zip(axes, MODELS, labels):
        summary = table.loc[key]
        ax.set_title(f"{label}  ·  {summary.accuracy:.1%}", loc="left", fontsize=13, fontweight="bold",
                     color="#142738", pad=10)
        ax.set_facecolor("#F6F7F7")
        ax.contour(lon, lat, local_basin, levels=basin_levels, colors="#9BABB0", linewidths=.75)
        ax.set(xlim=(left, right), ylim=(bottom, top), aspect=map_aspect)
        ax.xaxis.set_major_locator(MultipleLocator(.15))
        ax.yaxis.set_major_locator(MultipleLocator(.10))
        ax.xaxis.set_major_formatter(lon_formatter)
        ax.yaxis.set_major_formatter(lat_formatter)
        ax.grid(linestyle=":", linewidth=.65, color="#CED7DB")
        ax.tick_params(axis="both", labelcolor="#485B66", color="#A6B3B9", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#C1CED3")

        correct = points.loc[points[key + "_error"].eq("correct")]
        missed = points.loc[points[key + "_error"].eq("missed flood")]
        alarms = points.loc[points[key + "_error"].eq("false alarm")]
        ax.scatter(correct.lon, correct.lat, s=7, c=COLORS["correct"], linewidths=0, alpha=.48, zorder=2)
        ax.scatter(alarms.lon, alarms.lat, s=29, facecolors="none", edgecolors=COLORS["false alarm"],
                   linewidths=1.25, zorder=3)
        ax.scatter(missed.lon, missed.lat, s=28, color=COLORS["missed flood"], marker="x",
                   linewidths=1.35, zorder=4)
        ax.text(.0, -.19, f"{len(missed)} missed · {len(alarms)} false alarms", transform=ax.transAxes,
                fontsize=9.5, color="#354A56")

        end_lon, bar_lat = right - .018, bottom + .022
        bar_lon, _, _ = geod.fwd(end_lon, bar_lat, 270, 5000)
        ax.plot([bar_lon, end_lon], [bar_lat, bar_lat], c="#354A56", lw=1.6, zorder=5)
        ax.text((bar_lon + end_lon) / 2, bar_lat + .007, "5 km", fontsize=7.5,
                ha="center", va="bottom", color="#354A56")

    keys = [
        Line2D([], [], marker="x", color=COLORS["missed flood"], ls="None", ms=6, label="Missed flood"),
        Line2D([], [], marker="o", color=COLORS["false alarm"], markerfacecolor="none", ls="None",
               ms=6, label="False alarm"),
        Line2D([], [], marker="o", color=COLORS["correct"], ls="None", ms=4, label="Correct classification"),
        Line2D([], [], color="#9BABB0", lw=.9, label="HydroBASINS boundary"),
    ]
    fig.legend(handles=keys, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(.071, .0715),
               labelcolor="#354A56", fontsize=10, columnspacing=1.7)
    fig.text(.077, .044, "Sources  GeoSampa Civil Defense reports · Sentinel-1 dry controls · HydroBASINS level 6",
             color="#546975", fontsize=8.5, va="bottom")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    points, table = assemble()
    write_csv(points, HERE / "sao_paulo_errors.csv")
    map_errors(points, table)
    by_distance = points.assign(within_1km=points.distance_to_mapped_river_m.le(1000))
    for key in MODELS:
        print(key)
        print(pd.crosstab([by_distance.within_1km, by_distance.flood], by_distance[key + "_error"]).to_string())
