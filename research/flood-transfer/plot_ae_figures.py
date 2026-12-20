"""Plot external A/E comparisons, susceptibility maps, and the India training roster."""

import argparse
import sys
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
import rasterio

from map_ae import EXTERNAL_REGIONS, REGIONS, format_latitude, format_longitude

ROOT = Path(__file__).resolve().parent
SITE_LABELS = ["Nam Ngum", "Yeoju", "Lower Severn", "São Paulo"]
MODEL_COLORS = {"A": "#b45128", "E": "#147078"}
BASELINE_COLOR = "#7750a0"
AGREEMENT_COLORS = ["#dce6ec", "#cf6625", "#177f83", "#342458"]
AGREEMENT_LABELS = ["Neither above cutoff", "A only", "E only", "Both above cutoff"]
INK = "#17283a"
MUTED = "#42556a"
MASKED = "#f5f6f8"


def configure_plots():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#a3b1bd", "axes.linewidth": 0.65,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white", "savefig.dpi": 175,
    })


def save_figure(fig, path):
    fig.savefig(path, dpi=175)
    plt.close(fig)


def header(figure, title, subtitle, *, left=0.085):
    figure.text(left, 0.95, title, fontsize=20, fontweight="bold", color=INK, va="top")
    figure.text(left, 0.875, subtitle, fontsize=10.5, color=MUTED, va="top")


def read_metrics(research):
    manifest = json.loads((research / "models.json").read_text())
    frame = pd.read_csv(research / manifest["reference_metrics"]).set_index(["site", "model"])
    models = {key: frame.xs(key, level="model").loc[list(EXTERNAL_REGIONS)].copy() for key in MODEL_COLORS}
    for key, model in models.items():
        np.testing.assert_array_equal(model.cutoff, manifest["models"][key]["cutoff"])
        model["miss_rate"] = model.missed_flood / model.actual_flood
        model["false_alarm_rate"] = model.false_alarms / model.actual_dry
    return models


def benchmark_figure(models, output, *, errors=False):
    if errors:
        fields = [
            ("miss_rate", "Missed floods", "Share of labeled floods", "missed_flood", "actual_flood"),
            ("false_alarm_rate", "False alarms", "Share of labeled dry locations", "false_alarms", "actual_dry"),
        ]
        title = "Missed floods and false alarms at the locked cutoffs"
        subtitle = "Rates use each site's own labeled flood or dry total"
        limits = (0, 0.43)
    else:
        fields = [("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC"), ("f1", "Flood F1")]
        title = "A and E on the four external benchmark samples"
        subtitle = "Original 150k India-trained checkpoints · Accuracy and F1 use the locked cutoffs"
        limits = (0.70, 1.025)

    fig, axes = plt.subplots(1, len(fields), sharey=True, figsize=(12, 5.2))
    fig.subplots_adjust(left=0.124, right=0.975, top=0.75, bottom=0.2, wspace=0.2)
    header(fig, title, subtitle, left=0.124)
    y = np.arange(len(EXTERNAL_REGIONS))
    for ax, (metric, caption, *rates) in zip(axes, fields):
        ax.set_title(caption, fontweight="bold", color=INK, pad=10)
        ax.set(xlim=limits, ylim=(len(y) - 0.55, -0.55), yticks=y, yticklabels=SITE_LABELS)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color="#dfe7ec", linewidth=0.7, zorder=0)
        ax.grid(axis="y", color="#f0f3f6", linewidth=0.7, zorder=0)
        for key, offset in (("A", -0.16), ("E", 0.16)):
            model = models[key]
            values = model[metric].to_numpy()
            ax.scatter(values, y + offset, s=34, color=MODEL_COLORS[key], zorder=3)
            if errors:
                axis_title, numerator, denominator = rates
                ax.set_xlabel(axis_title)
                labels = [f"{count:,}/{total:,}" for count, total in zip(model[numerator], model[denominator])]
            else:
                labels = [f"{value:.2%}" for value in values]
            for value, row, label in zip(values, y + offset, labels):
                ax.annotate(label, (value, row), xytext=(5, 0), textcoords="offset points",
                            va="center", color=MODEL_COLORS[key], fontsize=8)

    handles = [Line2D([], [], ls="", marker="o", color=color, label=f"Model {key}")
               for key, color in MODEL_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.55, 0.035))
    save_figure(fig, output)


def check_raster(path, record, model_hash, cutoff):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"]:
        raise ValueError(f"{path.name} does not match the validated score raster")
    with rasterio.open(path) as src:
        tags = src.tags()
        if tags["checkpoint_sha256"] != model_hash or float(tags["cutoff"]) != cutoff:
            raise ValueError(f"Checkpoint or cutoff metadata differs for {path.name}")
        return src.read(1, masked=True), src.bounds, src.transform


def read_raster_pair(raster_dir, audit, site):
    models = audit["regions"][site]["models"]
    a, e = [check_raster(raster_dir / models[key]["raster"], models[key],
                         audit["model_sha256"][key], models[key]["cutoff"]) for key in ("A", "E")]
    if a[1:] != e[1:] or not np.array_equal(np.ma.getmaskarray(a[0]), np.ma.getmaskarray(e[0])):
        raise ValueError(f"A and E grid alignment differs for {site}")
    return a[0], e[0], a[1]


def detail_maps(raster_dir, audit, output):
    cmap = plt.get_cmap("YlOrRd").with_extremes(bad="#dbe5ed")
    agreement = ListedColormap(AGREEMENT_COLORS).with_extremes(bad=MASKED)
    mask_norm = BoundaryNorm(np.arange(-0.5, 4), agreement.N)
    score_norm = Normalize(0, 1)
    for site in audit["regions"]:
        region = audit["regions"][site]["models"]
        a, e, bounds = read_raster_pair(raster_dir, audit, site)
        a_high = (a > region["A"]["cutoff"]).astype(np.uint8)
        e_high = (e > region["E"]["cutoff"]).astype(np.uint8)
        calls = a_high + 2 * e_high
        counts = np.bincount(calls.compressed(), minlength=4)
        saved_counts = audit["regions"][site]["locked_cutoff_agreement_pixels"]
        np.testing.assert_array_equal(counts, [saved_counts[key] for key in ("neither", "a_only", "e_only", "both")])
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        aspect = 1 / np.cos(np.deg2rad((bounds.top + bounds.bottom) / 2))
        title, footprint, _ = REGIONS[site]

        fig, axes = plt.subplots(1, 3, figsize=(13, 5.7), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.082, right=0.965, top=0.78, bottom=0.26, wspace=0.19)
        header(fig, title, f"{footprint} · Original 150k India models · 3 arc-second grid")
        panels = [
            ("Model A · 17 predictor families", a, cmap, score_norm),
            ("Model E · 19 predictor families", e, cmap, score_norm),
            ("Where A and E exceed their cutoffs", calls, agreement, mask_norm),
        ]
        for ax, (caption, values, colors, norm) in zip(axes, panels):
            ax.imshow(values, cmap=colors, norm=norm, extent=extent, aspect=aspect, interpolation="nearest")
            ax.set_title(caption, color=INK, fontsize=11, fontweight="bold", pad=7)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(format_longitude))
            ax.yaxis.set_major_formatter(FuncFormatter(format_latitude))
            ax.tick_params(axis="both", length=2, labelsize=9)

        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=score_norm, cmap=cmap),
                               cax=fig.add_axes((0.13, 0.145, 0.45, 0.025)), orientation="horizontal")
        colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
        colorbar.set_label("Flood susceptibility score")
        legend = [Patch(facecolor=color, edgecolor="#7290a1", linewidth=0.4, label=label)
                  for color, label in zip([*AGREEMENT_COLORS, MASKED], [*AGREEMENT_LABELS, "Masked"])]
        fig.legend(handles=legend, loc="lower center", frameon=False, ncol=2, fontsize=8,
                   bbox_to_anchor=(0.827, 0.075))
        fig.text(0.085, 0.035, "Gray areas mark persistent water or missing terrain. A cutoff 0.24 · E cutoff 0.25.",
                 fontsize=9, color=MUTED)
        save_figure(fig, output / f"ae_external_{site}.png")


def cutoff_comparison_maps(raster_dir, audit, counts_dir, output):
    cmap = ListedColormap(AGREEMENT_COLORS).with_extremes(bad=MASKED)
    norm = BoundaryNorm(np.arange(-0.5, 4), cmap.N)
    labels = {"locked": "India-locked", "test_best": "Best on test sample"}
    for csv_path in sorted(counts_dir.glob("*_cutoff_grid_counts.csv")):
        site = csv_path.stem.removesuffix("_cutoff_grid_counts")
        a, e, bounds = read_raster_pair(raster_dir, audit, site)
        coverage = pd.read_csv(csv_path, float_precision="round_trip")
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        aspect = 1 / np.cos(np.deg2rad((bounds.top + bounds.bottom) / 2))

        fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.09, right=0.96, top=0.73, bottom=0.21, wspace=0.08)
        header(fig, REGIONS[site][0], "Flood susceptibility agreement at two cutoff settings", left=0.09)
        for ax, row in zip(axes, coverage.itertuples(), strict=True):
            calls = (a > row.a_cutoff).astype(np.uint8) + 2 * (e > row.e_cutoff)
            counts = np.bincount(calls.compressed(), minlength=4)
            np.testing.assert_array_equal(counts, [row.neither, row.a_only, row.e_only, row.both])
            assert counts.sum() == row.cells
            ax.imshow(calls, cmap=cmap, norm=norm, extent=extent, aspect=aspect, interpolation="nearest")
            ax.set_title(f"{labels[row.policy]}\nA > {row.a_cutoff:g}   ·   E > {row.e_cutoff:g}",
                         color=INK, fontweight="bold", pad=10)
            ax.set_xlabel(f"A flags {(row.a_only + row.both) / row.cells:.2%}   ·   "
                          f"E flags {(row.e_only + row.both) / row.cells:.2%}   ·   Both flag {row.both / row.cells:.2%}",
                          labelpad=8)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(format_longitude))
            ax.yaxis.set_major_formatter(FuncFormatter(format_latitude))
            ax.tick_params(length=2, labelsize=9)

        legend = [Patch(facecolor=color, edgecolor="#7290a1", linewidth=0.4, label=label)
                  for color, label in zip([*AGREEMENT_COLORS, MASKED], [*AGREEMENT_LABELS, "Masked"])]
        fig.legend(handles=legend, loc="lower center", frameon=False, ncol=5, bbox_to_anchor=(0.53, 0.06))
        fig.text(0.09, 0.035, f"Shares use all {coverage.cells.iloc[0]:,} mapped cells. "
                 "Best cutoffs were chosen on the site's labeled test sample.", fontsize=9, color=MUTED)
        save_figure(fig, output / f"ae_cutoff_comparison_{site}.png")


def baseline_figures(raster_dir, audit, counts_dir, output):
    model = audit["model"]
    cutoff = model["cutoff"]
    score_colors = plt.get_cmap("Purples").with_extremes(bad=MASKED)
    flag_colors = ListedColormap(["#e3ddeb", BASELINE_COLOR]).with_extremes(bad=MASKED)
    coverage = {}
    for site, record in audit["regions"].items():
        scores, bounds, _ = check_raster(raster_dir / record["raster"], record, model["sha256"], cutoff)
        flags = scores > cutoff
        assert scores.count() == record["valid_pixels"] and flags.sum() == record["above_cutoff"]
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        aspect = 1 / np.cos(np.deg2rad((bounds.top + bounds.bottom) / 2))
        locked = pd.read_csv(counts_dir / f"{site}_cutoff_grid_counts.csv").set_index("policy").loc["locked"]
        assert locked.cells == record["valid_pixels"]
        coverage[site] = [(locked.a_only + locked.both) / locked.cells, (locked.e_only + locked.both) / locked.cells,
                          record["above_cutoff"] / locked.cells]

        fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.09, right=0.96, top=0.77, bottom=0.23, wspace=0.08)
        header(fig, REGIONS[site][0], "Extra Trees 100k · 15 predictor families · 3 arc-second grid", left=0.09)
        for ax, values, colors, title in zip(axes, (scores, flags), (score_colors, flag_colors),
                                             ("Susceptibility score", f"Flagged above {cutoff:.2f}"), strict=True):
            ax.imshow(values, cmap=colors, vmin=0, vmax=1, extent=extent, aspect=aspect, interpolation="nearest")
            ax.set_title(title, color=INK, fontweight="bold", pad=8)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(format_longitude))
            ax.yaxis.set_major_formatter(FuncFormatter(format_latitude))
            ax.tick_params(length=2, labelsize=9)
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=score_colors),
                               cax=fig.add_axes((0.14, 0.125, 0.33, 0.024)), orientation="horizontal")
        colorbar.set_ticks([0, cutoff, 0.5, 0.75, 1])
        legend = [Patch(facecolor=color, edgecolor="#9a8ca7", linewidth=0.4, label=label)
                  for color, label in zip(["#e3ddeb", BASELINE_COLOR, MASKED], ("Unflagged", "Flagged", "Masked"))]
        fig.legend(handles=legend, loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(0.75, 0.101))
        fig.text(0.09, 0.04, f"{coverage[site][2]:.2%} of {record['valid_pixels']:,} mapped cells are flagged "
                 f"at the India-locked {cutoff:.2f} cutoff.", fontsize=10, color=MUTED)
        save_figure(fig, output / f"extra_trees_100k_{site}.png")

    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.75, bottom=0.17)
    header(fig, "How much of each site is flagged?", "Share of the common mapped grid at each model’s India-locked cutoff",
           left=0.09)
    positions = np.arange(len(coverage))
    for index, (label, color) in enumerate(zip(("Model A · 0.24", "Model E · 0.25", f"Extra Trees 100k · {cutoff:.2f}"),
                                               (*MODEL_COLORS.values(), BASELINE_COLOR), strict=True)):
        values = [shares[index] for shares in coverage.values()]
        bars = ax.barh(positions + (index - 1) * 0.22, values, height=0.17, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=5, fontsize=9, color=INK)
    ax.set(yticks=positions, yticklabels=[REGIONS[site][0].split(",")[0] for site in coverage], xlim=(0, 1.10))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.tick_params(axis="both", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 0.035))
    save_figure(fig, output / "extra_trees_100k_grid_coverage.png")


def training_figure(training_root, research, output):
    work = research / "work"
    for sub in ("river_predictor_trial", "locked_transfer", "laos_shared"):
        sys.path.insert(0, str(work / sub))
    from sample_rivers import ROSTERS

    parts = [pd.read_csv(training_root / "work" / file, usecols=["lon", "lat", "event", "flooded"])
             for file in ROSTERS]
    rows = pd.concat(parts, ignore_index=True)
    snapshot = pd.read_csv(research / "local_data/india_150k.csv.gz", usecols=["flood"])
    np.testing.assert_array_equal(rows.flooded, snapshot.flood)
    n_flood = int(rows.flooded.sum())
    n_events = rows.event.nunique()
    totals = np.cumsum([len(part) for part in parts])

    fig, (map_ax, stage_ax) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.09, right=0.975, top=0.78, bottom=0.19, wspace=0.28)
    header(fig, "Where the 150,000 Indian training rows came from",
           f"{n_events} flood-event groups · {n_flood:,} flood labels · {len(rows) - n_flood:,} dry labels",
           left=0.09)
    map_ax.scatter(rows.lon, rows.lat, s=1.5, color="#338b91", alpha=0.1, linewidths=0)
    original = parts[0]
    map_ax.scatter(original.lon, original.lat, s=1.5, color="#bb592b", alpha=0.18, linewidths=0)
    map_ax.set_aspect(1 / np.cos(np.deg2rad(rows.lat.median())))
    map_ax.set_title("Recorded sample coordinates", fontweight="bold", color=INK)
    map_ax.xaxis.set_major_locator(MaxNLocator(5))
    map_ax.yaxis.set_major_locator(MaxNLocator(5))
    map_ax.xaxis.set_major_formatter(FuncFormatter(format_longitude))
    map_ax.yaxis.set_major_formatter(FuncFormatter(format_latitude))
    map_ax.grid(color="#edf1f3")
    map_ax.set_axisbelow(True)
    sample_legend = [Line2D([], [], color=color, marker="o", ls="", markersize=5, label=label)
                     for color, label in [("#bb592b", "Original four events"), ("#338b91", "Added events")]]
    map_ax.legend(handles=sample_legend, loc="lower center", bbox_to_anchor=(0.5, -0.19), frameon=False,
                  ncol=2, fontsize=8)

    x = np.arange(len(totals))
    stage_ax.plot(x, totals, marker="o", color="#147078", lw=2.2, zorder=2)
    stage_ax.fill_between(x, totals, color="#e8f1f2")
    stage_ax.set_title("Cumulative Indian training rows", fontweight="bold", color=INK)
    stage_ax.set(ylim=(0, 171000), xticks=x,
                 xticklabels=[f"{p.event.nunique()} events\n" + ("original" if i == 0 else "added")
                              for i, p in enumerate(parts)])
    stage_ax.tick_params(axis="x", length=0, labelsize=8)
    stage_ax.yaxis.set_major_locator(MaxNLocator(5))
    stage_ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k"))
    stage_ax.grid(axis="y", color="#dfe7ec", linewidth=0.7)
    stage_ax.set_axisbelow(True)
    for index, total in enumerate(totals):
        stage_ax.annotate(f"{total:,}", (index, total), xytext=(0, 9), textcoords="offset points",
                          ha="center", color=INK, fontsize=9, fontweight="bold")
    save_figure(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=ROOT)
    parser.add_argument("--rasters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, help="Optional root of the archived training rosters")
    parser.add_argument("--map-validation", type=Path, help="Render only the detailed maps in this validation record")
    parser.add_argument("--cutoff-comparisons", type=Path, help="Render cutoff comparisons from the grid-count CSV directory")
    parser.add_argument("--baseline-validation", type=Path, help="Render the 100k maps and locked coverage comparison")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    configure_plots()
    if args.baseline_validation:
        counts_dir = args.research.resolve().parents[1] / "dashboard/data"
        baseline_figures(args.rasters, json.loads(args.baseline_validation.read_text()), counts_dir, args.output)
        return
    if args.cutoff_comparisons:
        path = args.map_validation or args.research / "outputs/ae_external_map_validation.json"
        cutoff_comparison_maps(args.rasters, json.loads(path.read_text()), args.cutoff_comparisons, args.output)
        return
    if args.map_validation:
        detail_maps(args.rasters, json.loads(args.map_validation.read_text()), args.output)
        return
    models = read_metrics(args.research)
    benchmark_figure(models, args.output / "ae_external_benchmark_metrics.png")
    benchmark_figure(models, args.output / "ae_external_error_rates.png", errors=True)
    audit = json.loads((args.research / "outputs/ae_external_map_validation.json").read_text())
    detail_maps(args.rasters, audit, args.output)
    if args.training_root:
        training_figure(args.training_root, args.research, args.output / "ae_india_training_coverage.png")


if __name__ == "__main__":
    main()
