"""Generate cutoff curves and publication figures from the archived test predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from dashboard.data_sources import FIGURES, SCORECARD_COLORS, SCORECARD_CUTOFF_CURVES, SITES, TEST_CUTOFF_TRADEOFF_CURVES
from dashboard.prepare_scorecard_cutoffs import benchmark_rows, threshold_counts
from dashboard.sites import ALL_SCORECARD_SITES, BEST_CUTOFF_RESULTS, HIGHLIGHT_SITES, SCORECARD_MODELS


def generate_curves(work, peaks, *, exact_sites=None):
    results = []
    for source, score_column, locked in benchmark_rows():
        if exact_sites is not None and locked.site not in exact_sites:
            continue
        peak = peaks.loc[(locked.site, locked.model)]
        points = pd.read_csv(work / source, usecols=["flood", score_column], float_precision="round_trip")
        assert len(points) == peak.n == locked.n
        flood = points.flood.to_numpy(dtype=bool)
        scores = points[score_column].to_numpy()
        if exact_sites is None:
            site_peaks = peaks.loc[locked.site]
            cutoffs = np.r_[np.linspace(0, 1, 101).round(2), site_peaks.locked_cutoff, site_peaks.cutoff]
        else:
            cutoffs = np.r_[0.0, 1.0, scores, locked.cutoff, peak.cutoff]
        cutoffs = np.unique(cutoffs)
        caught, alarms = threshold_counts(flood, scores, cutoffs)
        accuracy = (caught + (~flood).sum() - alarms) / len(flood)
        locked_index, peak_index = np.searchsorted(cutoffs, [locked.cutoff, peak.cutoff])
        np.testing.assert_allclose(accuracy[[locked_index, peak_index]], [locked.accuracy, peak.accuracy],
                                   rtol=0, atol=1e-12)
        np.testing.assert_array_equal([caught[peak_index], alarms[peak_index]], [peak.caught_flood, peak.false_alarms])
        results.append(pd.DataFrame({
            "site": locked.site, "model": locked.model, "cutoff": cutoffs, "accuracy": accuracy,
            "f1": 2 * caught / (flood.sum() + caught + alarms), "caught_flood": caught, "false_alarms": alarms,
        }))
    curves = pd.concat(results, ignore_index=True)
    expected = peaks if exact_sites is None else peaks.loc[list(exact_sites)]
    assert len(results) == len(expected)
    return curves


def export_oman_points(work):
    labels = work / "eight_external_150k/points/oman_labels.csv"
    receipt = json.loads(labels.with_suffix(".json").read_text())
    assert hashlib.sha256(labels.read_bytes()).hexdigest() == receipt["coordinate_file_sha256"]
    points = pd.read_csv(labels, usecols=["rid", "lon", "lat", "flood"], float_precision="round_trip")
    scores = pd.read_csv(work / "india_def_150k/results/oman_predictions.csv.gz",
                         usecols=["rid", "flood", "A_score", "E_score"], float_precision="round_trip")
    np.testing.assert_array_equal(points[["rid", "flood"]], scores[["rid", "flood"]])
    points.merge(scores, on=["rid", "flood"], validate="one_to_one").to_csv(
        SCORECARD_CUTOFF_CURVES.with_name("oman_test_points.csv"), index=False,
    )


def save_accuracy_gains(peaks):
    gain = 100 * (peaks.accuracy - peaks.locked_accuracy)
    grid = gain.unstack().loc[list(ALL_SCORECARD_SITES), list(SCORECARD_MODELS)]
    figure, ax = plt.subplots(figsize=(7.7, 6.0), layout="constrained")
    heatmap = ax.imshow(grid, cmap="GnBu", vmin=0, vmax=grid.to_numpy().max(), aspect="auto")
    ax.set_yticks(range(len(grid)), [label.split(",")[0] for label in ALL_SCORECARD_SITES.values()])
    ax.set_xticks(range(len(grid.columns)), [SCORECARD_MODELS[model] for model in grid.columns])
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    for (row, column), value in np.ndenumerate(grid.to_numpy()):
        color = "white" if heatmap.norm(value) > .68 else "#172B3A"
        ax.text(column, row, f"+{value:.2f}", ha="center", va="center", color=color, fontsize=10)
    figure.colorbar(heatmap, ax=ax, label="Accuracy gain (percentage points)", shrink=.62, pad=.04)
    ax.set_title("Accuracy gained by selecting cutoffs on each test sample", loc="left", pad=14)
    figure.savefig(FIGURES / "external_cutoff_accuracy_gains.png", dpi=200)
    plt.close(figure)


def save_accuracy_curves(curves, peaks):
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True, sharey=True)
    figure.subplots_adjust(left=.10, right=.975, top=.83, bottom=.12, hspace=.34, wspace=.10)
    for ax, (site, label) in zip(axes.flat, SITES.items()):
        for model, color in SCORECARD_COLORS.items():
            points = curves.get_group((site, model))
            peak = peaks.loc[(site, model)]
            ax.plot(points.cutoff, points.accuracy, color=color, linewidth=1.5)
            ax.scatter(peak.locked_cutoff, peak.locked_accuracy, marker="o", facecolors="white", edgecolors=color, zorder=3)
            ax.scatter(peak.cutoff, peak.accuracy, marker="D", color=color, s=25, zorder=3)
        ax.set_title(label.split(",")[0], loc="left")
        ax.set(xlim=(0, 1), ylim=(.45, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#DCE5EA", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    legend = [Line2D([0], [0], color=color, label=SCORECARD_MODELS[model]) for model, color in SCORECARD_COLORS.items()]
    legend.extend([
        Line2D([0], [0], marker="o", markerfacecolor="white", color="#253744", linestyle="none", label="India-locked"),
        Line2D([0], [0], marker="D", color="#253744", linestyle="none", label="Best on test sample"),
    ])
    figure.suptitle("External test accuracy across cutoffs", fontsize=15, y=.98)
    figure.supxlabel("Score cutoff", y=.025)
    figure.supylabel("Test-sample accuracy", x=.02)
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .92),
                  ncols=5, frameon=False, fontsize=9)
    figure.savefig(FIGURES / "external_cutoff_accuracy_curves.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Workspace work directory with archived predictions")
    parser.add_argument("--dashboard-data-only", action="store_true", help="Update the dashboard data without redrawing the PNGs")
    args = parser.parse_args()
    peaks = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"])
    curves = generate_curves(args.work.resolve(), peaks)
    curves.to_csv(SCORECARD_CUTOFF_CURVES, index=False, float_format="%.12g")
    tradeoff_curves = generate_curves(args.work.resolve(), peaks, exact_sites=HIGHLIGHT_SITES)
    tradeoff_curves[["site", "model", "cutoff", "caught_flood", "false_alarms"]].to_csv(
        TEST_CUTOFF_TRADEOFF_CURVES, index=False,
    )
    export_oman_points(args.work.resolve())
    if not args.dashboard_data_only:
        save_accuracy_gains(peaks)
        save_accuracy_curves(curves.groupby(["site", "model"]), peaks)
