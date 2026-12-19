"""Build the publication figures from the saved dashboard and transfer results."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.data_sources import DATA, MODEL_COLORS, MODEL_MANIFEST, TRANSFER
from dashboard.methods import ALL_EVENTS, EVENT_HOLDOUTS, cutoff_curve
from dashboard.predictor_audit import RELEASED_INPUTS, STUDIES, STUDY_INPUTS, study_counts
from dashboard.predictors import INDIA, METRICS, SCREEN, family_name, predictor_trials

OUT = TRANSFER / "outputs" / "figures"
INK = "#203545"
MUTED = "#526777"
BLUE = "#40669C"
PURPLE = "#77548D"
PALE = "#DCE6ED"


def finish(figure, name, title, subtitle):
    figure.suptitle(title, fontweight="bold", fontsize=18, color=INK)
    figure.supxlabel(subtitle, fontsize=9, color=MUTED)
    for extension in ("png", "pdf"):
        figure.savefig(OUT / f"{name}.{extension}", dpi=180, facecolor="white")
    plt.close(figure)


def importance_figure():
    drops = pd.read_csv(DATA / "ae_predictor_importance.csv").groupby(["family", "model"]).auc_drop.mean().unstack()
    drops = drops.loc[drops.max(axis=1).sort_values().index]
    figure, ax = plt.subplots(figsize=(9.5, 8.1), layout="constrained")
    y = np.arange(len(drops))
    for model, shift in (("A", 0.18), ("E", -0.18)):
        valid = drops[model].notna()
        ax.barh(y[valid] + shift, drops.loc[valid, model], height=0.33,
                color=MODEL_COLORS[model], label=f"Model {model}")
    ax.set(yticks=y, yticklabels=drops.index.map(family_name),
           xlabel="Mean held-out ROC-AUC drop after shuffling")
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.grid(axis="x", alpha=0.18)
    ax.legend(frameon=False)
    finish(figure, "ae_150k_predictor_importance", "Which inputs matter most to A and E?",
           "Five India folds, 45 held-out event groups, three shuffles per family per fold")


def trial_figure():
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), layout="constrained", sharey=True)
    stages = (SCREEN, "Group hydrology and soil predictors")
    titles = ("32k rows · Four event holdouts", "150k rows · Three regional holdouts")
    for ax, stage, title in zip(axes, stages, titles, strict=True):
        scores, sets = predictor_trials(stage)
        scores = scores.loc[scores.site.eq(INDIA)].set_index("variant").reindex(sets)
        ticks = [str(len(columns)) if stage == SCREEN else f"{variant} · {len(columns)}"
                 for variant, columns in sets.items()]
        for (metric, column), color, marker, shift in zip(
            METRICS.items(), (BLUE, MODEL_COLORS["E"], PURPLE), ("o", "s", "D"), (-0.13, 0, 0.13), strict=True
        ):
            ax.plot(np.arange(len(ticks)) + shift, scores[column], color=color, marker=marker,
                    linestyle="-" if stage == SCREEN else "none", label=metric)
        ax.set(title=title, xticks=np.arange(len(ticks)), xticklabels=ticks, xlabel="Predictor families")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Mean holdout score")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False, loc="best")
    finish(figure, "india_predictor_trial_scores", "How model scores moved across predictor trials",
           "Each point uses its run’s saved cutoff. The two panels use different samples and validation designs.")


def overlap_figure():
    figure, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    rows = [study_counts(study) for study in STUDIES]
    shared = np.array([row["In either"] for row in rows])
    outside = np.array([row["Outside both"] for row in rows])
    y = np.arange(len(rows))
    ax.barh(y, shared, color=MODEL_COLORS["E"], label="In A or E")
    ax.barh(y, outside, left=shared, color=PALE, label="Outside both")
    for i, total in enumerate(shared + outside):
        ax.text(total + 0.15, i, str(total), va="center", color=INK)
    ax.set(yticks=y, yticklabels=[study["site"] for study in STUDIES],
           xlim=(0, max(shared + outside) + 2), xlabel="Predictor families listed in each study")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    finish(figure, "external_predictor_overlap", "Predictor overlap across 10 external studies",
           f"{len(STUDY_INPUTS)} distinct study concepts · {len(STUDY_INPUTS & RELEASED_INPUTS)} present in the released models")


def cutoff_figure():
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), layout="constrained", sharey=True)
    for ax, model in zip(axes, ("A", "E"), strict=True):
        curve = cutoff_curve(model, ALL_EVENTS, EVENT_HOLDOUTS)
        for metric, color in (
            ("Flood F1", MODEL_COLORS["E"]), ("Flood recall", BLUE), ("False alarm rate", MODEL_COLORS["A"])
        ):
            ax.plot(curve.index / 100, curve[metric], linewidth=2, color=color, label=metric)
        locked = MODEL_MANIFEST["models"][model]["cutoff"]
        ax.axvline(locked, color=MUTED, linestyle="--", linewidth=1.3)
        ax.set(title=f"Model {model} · Locked cutoff {locked:.2f}", ylim=(0, 1.02), xlabel="Score cutoff")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Mean event metric")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False)
    finish(figure, "ae_india_45_event_cutoff_curves", "Cutoff trade-offs across 45 Indian event groups",
           "Each event group has equal weight. Dashed lines mark the released cutoffs.")


def bonn_figure():
    results = pd.read_csv(TRANSFER / "outputs" / "bonn_2021" / "results.csv").set_index("model")
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained")
    for ax, columns, labels, percent in (
        (axes[0], ["accuracy", "roc_auc", "flood_f1"], ["Accuracy", "ROC-AUC", "Flood F1"], True),
        (axes[1], ["caught_flood", "missed_flood", "false_alarms"], ["Caught", "Missed", "False alarms"], False),
    ):
        for model, shift in (("A", -0.18), ("E", 0.18)):
            values = results.loc[model, columns]
            bars = ax.bar(np.arange(len(columns)) + shift, values, width=0.33, color=MODEL_COLORS[model],
                          label=f"{model} · {results.loc[model, 'cutoff']:.2f}")
            bar_labels = [f"{value:.3f}" if column == "roc_auc" else f"{value:.1%}" if percent else str(int(value))
                          for column, value in zip(columns, values, strict=True)]
            ax.bar_label(bars, bar_labels, fontsize=8, padding=3)
        ax.set(xticks=np.arange(len(columns)), xticklabels=labels)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylim(0, 1.03)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(ylim=(0, 670), ylabel="Sample count")
    axes[1].legend(frameon=False)
    finish(figure, "ae_bonn_2021_benchmark", "Bonn flood, Germany · 15 July 2021",
           "600 flood and 600 dry cells · Copernicus EMSR517 and Sentinel-1 · Released India-trained models")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A3B1BD", "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "pdf.fonttype": 42,
    })
    importance_figure()
    trial_figure()
    overlap_figure()
    cutoff_figure()
    bonn_figure()
