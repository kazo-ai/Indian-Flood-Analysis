import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

REPO = Path("work/repo")
FIGURES = Path("outputs/figures")
BLUE = "#0072B2"
ORANGE = "#B34E15"
INK = "#243443"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
})

def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(Path("work") / f"{name}.png", dpi=230)
    plt.close(figure)

def study_windows():
    config = ast.parse((REPO / "config.py").read_text())
    events = next(
        ast.literal_eval(node.value)
        for node in config.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "EVENTS" for target in node.targets)
    )
    assert events["assam_2020"]["bbox"] == events["assam_2022"]["bbox"]

    region_labels = {
        "assam_2020": ("Assam 2020, 2022", (93.5, 31.1), BLUE),
        "bihar_2020": ("Bihar 2020", (82.5, 28.7), ORANGE),
        "kerala_2018": ("Kerala 2018", (78.8, 13.0), "#4B6649"),
    }

    fig, ax = plt.subplots(figsize=(3.45, 2.60))
    fig.subplots_adjust(left=0.17, right=0.94, top=0.97, bottom=0.19)
    ax.set_xlim(68, 100)
    ax.set_ylim(6, 33)
    ax.set_facecolor("#F5F9FC")
    land = json.loads(Path("work/natural_earth_50m_land.geojson").read_text())
    for feature in land["features"]:
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        for rings in polygons:
            exterior = rings[0]
            xs, ys = zip(*exterior)
            if max(xs) < 68 or min(xs) > 100 or max(ys) < 6 or min(ys) > 33:
                continue
            ax.add_patch(Polygon(exterior, facecolor="#F1F0E9", edgecolor="#7E8D93", linewidth=0.45))

    ax.set_xticks([70, 80, 90, 100], labels=["70°E", "80°E", "90°E", "100°E"])
    ax.set_yticks([10, 20, 30], labels=["10°N", "20°N", "30°N"])
    ax.tick_params(length=2, pad=2)
    ax.set_xlabel("Longitude", labelpad=3)
    ax.set_ylabel("Latitude", labelpad=4)
    ax.grid(color="#92A0A7", alpha=0.38, linewidth=0.45, linestyle=":", zorder=2)
    for spine in ax.spines.values():
        spine.set_color("#84929A")

    for event, (label, position, color) in region_labels.items():
        west, south, east, north = events[event]["bbox"]
        ax.add_patch(Rectangle((west, south), east - west, north - south,
                               edgecolor=color, facecolor="white", linewidth=1.2, zorder=4))
        ax.annotate(label, ((west + east) / 2, (south + north) / 2),
                    xytext=position, textcoords="data", color=INK,
                    ha="center", va="center", weight="normal", zorder=5,
                    bbox={"pad": 1.0, "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
                    arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": color})
    save(fig, "study_windows")

def event_comparison():
    archive = REPO / "outputs/final_evaluation"
    models = {
        "LR": ("Logistic regression", "#555B61", "o", -0.20),
        "H2 Soft-Voting (RF+XGB+MLP)": ("H2 Soft-Voting", ORANGE, "s", 0),
        "M21 Extra Trees": ("M21 Extra Trees", BLUE, "D", 0.20),
    }
    events = {
        "assam_2020": "Assam 2020",
        "assam_2022": "Assam 2022",
        "bihar_2020": "Bihar 2020",
        "kerala_2018": "Kerala 2018",
    }
    rows = defaultdict(dict)
    with (archive / "results_per_fold.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["cv"] == "event" and row["status"] == "ok" and row["model"] in models:
                event = row["test_events"]
                assert event in events and event not in rows[row["model"]]
                rows[row["model"]][event] = (int(row["fold"]), row["train_events"], int(row["test_rows"]), float(row["AUC"]))
    with (archive / "combined_event_leaderboard.csv").open(newline="") as fh:
        means = {row["model"]: float(row["AUC_mean"]) for row in csv.DictReader(fh)}
    for name in models:
        assert set(rows[name]) == set(events)
        assert abs(mean(result[-1] for result in rows[name].values()) - means[name]) < 1e-12
    for event in events:
        assert len({rows[name][event][:-1] for name in models}) == 1

    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.94, bottom=0.34)
    for i in (0, 2):
        ax.axhspan(i - 0.48, i + 0.48, color="#F2F5F7", zorder=0)
    for name, (label, color, marker, offset) in models.items():
        ax.plot([rows[name][event][-1] for event in events],
                [i + offset for i in range(len(events))],
                linestyle="none", marker=marker, markersize=4.3,
                color=color, label=label, zorder=3)
    ax.set_xlim(0.67, 1.0)
    ax.set_ylim(3.48, -0.48)
    ax.set_xticks([0.70, 0.80, 0.90, 1.00], labels=["0.70", "0.80", "0.90", "1.00"])
    ax.set_yticks(range(len(events)), labels=events.values())
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.set_xlabel("Held-out ROC-AUC", labelpad=2)
    ax.grid(axis="x", color="#C3CDD2", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#84929A")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False,
               bbox_to_anchor=(0.5, 0.032), handlelength=1, handletextpad=0.3,
               columnspacing=0.85, fontsize=6.6)
    save(fig, "event_auc_comparison")

study_windows()
event_comparison()
