"""Compare susceptibility maps and archived scores for India-trained models."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.comparison_share import copy_view
from dashboard.data_sources import (
    DATA, EXTENDED_100K_RESULTS, FIGURES, MODEL_LABELS, MODEL_MANIFEST, REPOSITORY,
    SCORECARD_COLORS, SCORECARD_CUTOFF_CURVES, SITES, TRANSFER, external_map_region, raster_download, read_csv,
)
from dashboard.site_errors import (
    ALL_TEST_CHANGES, ERROR_MODELS, TEST_CHANGE_TYPES, render_test_cutoff_changes, render_test_errors,
)
from dashboard.swipe_map import render_swipe_map

AGREEMENT_COLORS = ("#DCE6EC", "#CF6625", "#177F83", "#342458")
CHANGE_COLORS = ("#A13D66", "#DCE6EC", "#147078")
COMPARE_CUTOFFS = "Compare cutoffs"
MAP_VIEWS = ("Scores", "A/E swipe", "Cutoff agreement", COMPARE_CUTOFFS, "Show test errors", "Published figure")
MAP_PAIRS = {"ae": ("A", "E"), "a-100k": ("A", "100k"), "e-100k": ("E", "100k")}
PAIR_MAP_VIEWS = ("Scores", "A/E swipe", "Cutoff agreement", COMPARE_CUTOFFS, "Show test errors", "Published figure")
SCORECARD_METRICS = {
    "accuracy": ("Accuracy", "percent"),
    "roc_auc": ("ROC-AUC", "%.3f"),
    "f1": ("Flood F1", "%.3f"),
    "recall": ("Flood recall", "percent"),
    "caught_flood": ("Floods caught", "localized"),
    "missed_flood": ("Missed floods", "localized"),
    "false_alarms": ("False alarms", "localized"),
    "cutoff": ("Score cutoff", "%.5f"),
}
SCORECARD_PANELS = {"scorecard": "Benchmark highlights", "all-sites": "All-site scorecard"}
SCORECARD_CUTOFFS = {"locked": "India-locked", "test_best": "Best on test sample"}
SCORECARD_MODELS = MODEL_LABELS
ALL_SCORECARD_SITES = SITES | {
    "yangon": "Yangon, Myanmar",
    "sylhet": "Sylhet, Bangladesh",
    "italy": "Forlì, Italy",
    "demak": "Semarang–Demak, Indonesia",
    "busan": "Busan, South Korea",
    "yom": "Yom River, Thailand",
    "oman": "Al Mudhaibi, Oman",
    "shebelle": "Shebelle, Somalia",
    "bonn": "Bonn, Germany",
}
HIGHLIGHT_SITES = {site: ALL_SCORECARD_SITES[site] for site in ("yeoju", "england", "sao_paulo", "oman")}
STUDY_SITES = HIGHLIGHT_SITES
ARCHIVE_100K = TRANSFER / "work/india_events_100k/results/external_scores.csv"
BONN_RESULTS = TRANSFER / "outputs/bonn_2021/results.csv"
BEST_CUTOFF_RESULTS = TRANSFER / "outputs/external_best_accuracy_cutoffs.csv"
PUBLISHED_BENCHMARKS = DATA / "external_benchmarks.csv"


@st.cache_data(show_spinner=False)
def load_preview(site, include_baseline=False):
    with np.load(DATA / f"{site}.npz", allow_pickle=False) as archive:
        preview = {name: archive[name] for name in ("lon", "lat", "A", "E")}
    if include_baseline:
        with np.load(DATA / f"{site}_100k.npz", allow_pickle=False) as archive:
            preview["100k"] = archive["scores"]
    return preview


def categorical_scale(colors):
    return [(edge / len(colors), color) for index, color in enumerate(colors) for edge in (index, index + 1)]


def make_map(site, view, cutoffs):
    if view == "Cutoff agreement":
        return make_agreement_map(site, {"": cutoffs}, view)

    preview = load_preview(site, "100k" in cutoffs)
    coords = {"x": preview["lon"], "y": preview["lat"]}
    models = MODEL_MANIFEST["models"]
    titles = tuple(f"{MODEL_LABELS[name]} · {models[name]['predictors'] if name in models else 15} predictor families"
                   for name in cutoffs)
    figure = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.08, subplot_titles=titles)
    for column, name in enumerate(cutoffs, start=1):
        figure.add_trace(go.Heatmap(
            **coords, z=preview[name], coloraxis="coloraxis", hoverongaps=False,
            hovertemplate=f"{MODEL_LABELS[name]}: %{{z:.3f}}<br>%{{y:.4f}}°, %{{x:.4f}}°<extra></extra>",
        ), row=1, col=column)
    figure.update_coloraxes(colorscale="YlOrRd", cmin=0, cmax=1,
                            colorbar={"title": "Score", "len": 0.8, "thickness": 14})
    return style_raster_map(figure, site, view, 2)


def make_agreement_map(site, policies, view):
    left, right = next(iter(policies.values()))
    preview = load_preview(site, "100k" in (left, right))
    titles = tuple(f"{label}<br><sup>{left} &gt; {cutoffs[left]:g} · {right} &gt; {cutoffs[right]:g}</sup>"
                   if label else "" for label, cutoffs in policies.items())
    figure = make_subplots(rows=1, cols=len(policies), shared_yaxes=True, horizontal_spacing=0.08, subplot_titles=titles)
    for column, cutoffs in enumerate(policies.values(), start=1):
        left_scores, right_scores = preview[left], preview[right]
        flags = (left_scores > cutoffs[left]).astype(float) + 2 * (right_scores > cutoffs[right])
        flags[~np.isfinite(left_scores) | ~np.isfinite(right_scores)] = np.nan
        figure.add_trace(go.Heatmap(
            x=preview["lon"], y=preview["lat"], z=flags, coloraxis="coloraxis", hoverongaps=False,
            customdata=np.stack((left_scores, right_scores), axis=-1),
            hovertemplate=(
                f"{left}: %{{customdata[0]:.3f}}<br>{right}: %{{customdata[1]:.3f}}"
                "<br>%{y:.4f}°, %{x:.4f}°<extra></extra>"
            ),
        ), row=1, col=column)
    colors = AGREEMENT_COLORS if right == "E" else (AGREEMENT_COLORS[0], SCORECARD_COLORS[left],
                                                     SCORECARD_COLORS[right], "#253342")
    figure.update_coloraxes(cmin=-0.5, cmax=3.5, colorscale=categorical_scale(colors),
                            colorbar={"tickmode": "array", "tickvals": list(range(4)), "thickness": 14,
                                      "ticktext": ("Neither", f"{left} only", f"{right} only", "Both")})
    return style_raster_map(figure, site, f"{view}-{left}-{right}", len(policies))


def make_cutoff_change_map(site, model, locked, best):
    preview = load_preview(site, model == "100k")
    scores = preview[model]
    changes = (scores > best).astype(float) - (scores > locked)
    changes[~np.isfinite(scores)] = np.nan
    figure = go.Figure(go.Heatmap(
        x=preview["lon"], y=preview["lat"], z=changes, customdata=scores, hoverongaps=False,
        colorscale=categorical_scale(CHANGE_COLORS), zmin=-1.5, zmax=1.5,
        colorbar={"tickmode": "array", "tickvals": (-1, 0, 1), "thickness": 14,
                  "ticktext": ("No longer flagged", "Unchanged", "Newly flagged")},
        hovertemplate="Score: %{customdata:.5f}<br>%{y:.4f}°, %{x:.4f}°<extra></extra>",
    ))
    return style_raster_map(figure, site, f"cutoff-change-{model}", 1)


def style_raster_map(figure, site, view, columns):
    west, south, east, north = external_map_region(site)["bbox"]
    ratio = 1 / np.cos(np.deg2rad((south + north) / 2))
    figure.update_xaxes(range=[west, east], title_text="Longitude", tickformat=".2f", constrain="domain",
                        showgrid=False, zeroline=False)
    if columns > 1:
        figure.update_xaxes(matches="x", row=1, col=2)
    figure.update_yaxes(range=[south, north], tickformat=".2f", constrain="domain",
                        showgrid=False, zeroline=False)
    figure.update_layout(
        yaxis={"scaleanchor": "x", "scaleratio": ratio, "title": "Latitude"},
        margin={"l": 48, "r": 24, "t": 54 if columns > 1 else 15, "b": 42},
        height=470, dragmode="zoom",
        plot_bgcolor="#E7EDF2", uirevision=f"{site}-{view}",
    )
    return figure


def comparison_defaults():
    query = st.query_params

    def choice(key, options):
        value = query.get(key)
        return value if value in options else next(iter(options))

    site = choice("site", STUDY_SITES)
    pair = choice("pair", MAP_PAIRS)
    return {
        "comparison_view": SCORECARD_PANELS.get(query.get("panel"), "Study area"),
        "scorecard_metric": choice("metric", SCORECARD_METRICS),
        "scorecard_cutoff": choice("cutoff", SCORECARD_CUTOFFS),
        "study_area": site,
        "map_view": choice("map", MAP_VIEWS),
        "map_pair": pair,
        "show_100k_maps": pair != "ae",
        "show_cutoff_changes": query.get("change") in MODEL_LABELS,
        "cutoff_change_model": choice("change", MODEL_LABELS),
        "show_test_cutoff_changes": query.get("error_change") in MODEL_LABELS,
        "test_cutoff_change_model": choice("error_change", MODEL_LABELS),
        "test_cutoff_change_type": choice("change_type", TEST_CHANGE_TYPES),
        "error_model_filter": choice("model", ERROR_MODELS),
        "show_missed_floods": query.get("missed") != "0",
        "show_false_alarms": query.get("alarms") != "0",
    }


def open_scorecard_site(sites):
    cells = st.session_state.scorecard_sites["selection"]["cells"]
    if cells:
        st.session_state.study_area = sites[cells[0][0]]
        st.session_state.comparison_view = "Study area"


def scorecard_scores(released):
    old = read_csv(ARCHIVE_100K)
    old = old.loc[old.model_key.eq("more") & old.cutoff_policy.eq("india_locked")]
    old = old.rename(columns={"region": "site"}).assign(model="100k", actual_dry=old.n - old.actual_flood)
    additional = read_csv(EXTENDED_100K_RESULTS)
    bonn = read_csv(BONN_RESULTS).rename(columns={"flood_f1": "f1"})
    bonn = bonn.assign(site="bonn", recall=bonn.caught_flood / bonn.actual_flood)
    fields = ["site", "model", "n", "actual_flood", "actual_dry", *SCORECARD_METRICS]
    return pd.concat([frame[fields] for frame in (released, old, additional, bonn)], ignore_index=True)


def published_comparisons(sites, metrics):
    benchmarks = pd.read_csv(PUBLISHED_BENCHMARKS).set_index("site").loc[sites]
    scores = metrics.set_index(["site", "model"])
    results = []
    for site, benchmark in benchmarks.iterrows():
        if pd.isna(benchmark.value):
            results.append("Flood map only")
            continue
        if benchmark.metric == "roc_auc":
            results.append(f"{benchmark.value:.3f} ROC-AUC")
            continue

        models = scores.loc[site].reindex(SCORECARD_MODELS)
        values = models.accuracy
        if benchmark.metric == "balanced_accuracy":
            dry = models.n - models.caught_flood - models.missed_flood
            values = (models.recall + (dry - models.false_alarms) / dry) / 2
        label = "bal. accuracy" if benchmark.metric == "balanced_accuracy" else "accuracy"
        higher = "/".join(values.index[values > benchmark.value])
        marker = f" 🟢 {higher}" if higher else ""
        results.append(f"{benchmark.value:.2%} {label}{marker}")
    return results


def select_cutoff(container):
    return container.radio("Cutoff policy", tuple(SCORECARD_CUTOFFS), horizontal=True,
                           format_func=SCORECARD_CUTOFFS.__getitem__, key="scorecard_cutoff")


def render_cutoff_curves(site_names, metrics=None, *, panel="scorecard"):
    if metrics is None:
        metrics = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip")
    with st.expander("Cutoff curves" if panel == "scorecard" else "External cutoff curves"):
        site_control, overlay = st.columns([2, 1], vertical_alignment="bottom")
        site = site_control.selectbox("Study area", list(site_names), format_func=site_names.__getitem__,
                                      key=f"{panel}_curve_site")
        show_baseline = overlay.toggle("Show Extra Trees 100k", key=f"{panel}_cutoff_100k")
        models = tuple(SCORECARD_MODELS) if show_baseline else ("A", "E")
        curves = read_csv(SCORECARD_CUTOFF_CURVES)
        curves = curves.loc[curves.site.eq(site)].set_index(["model", "cutoff"])
        cutoffs = sorted(curves.index.unique("cutoff"))
        shared_cutoff = st.select_slider("Shared cutoff", options=cutoffs, value=0.25,
                                         format_func=lambda value: f"{value:g}", key="shared_score_cutoff")
        comparison = curves.xs(shared_cutoff, level="cutoff").loc[list(models)]
        results = pd.DataFrame({
            "Accuracy": comparison.accuracy.map("{:.2%}".format),
            "Flood F1": comparison.f1.map("{:.3f}".format),
            "Floods caught": comparison.caught_flood.map("{:,}".format),
            "False alarms": comparison.false_alarms.map("{:,}".format),
        }).rename(index=SCORECARD_MODELS).T
        st.dataframe(results, width="stretch", key="shared_cutoff_metrics")
        peaks = metrics.loc[metrics.site.eq(site)].set_index("model")
        figure = go.Figure()
        for model in models:
            label = MODEL_LABELS[model]
            points = curves.loc[model]
            peak = peaks.loc[model]
            color = SCORECARD_COLORS[model]
            figure.add_scatter(
                x=points.index, y=points.accuracy, mode="lines", name=label, legendgroup=model,
                line={"color": color}, customdata=points[["f1", "caught_flood", "false_alarms"]],
                hovertemplate=("Cutoff %{x:.5g}<br>Accuracy %{y:.2%}<br>Flood F1 %{customdata[0]:.3f}"
                               "<br>Floods caught %{customdata[1]:,.0f}<br>False alarms %{customdata[2]:,.0f}"),
            )
            figure.add_scatter(
                x=[peak.locked_cutoff, peak.cutoff], y=[peak.locked_accuracy, peak.accuracy],
                mode="markers", name=label, legendgroup=model, showlegend=False,
                marker={"symbol": ["circle-open", "diamond"], "color": color, "size": 9},
                text=["India-locked", "Best on test sample"], hovertemplate="%{text}<br>%{x:g} · %{y:.2%}",
            )
        figure.add_vline(x=shared_cutoff, line_dash="dash", line_color="#7A8491", opacity=.8)
        figure.update_xaxes(title_text="Score cutoff", range=[0, 1])
        figure.update_yaxes(title_text="Test-sample accuracy", tickformat=".0%")
        figure.update_layout(height=340, margin={"l": 45, "r": 18, "t": 10, "b": 60},
                             legend={"orientation": "h", "y": -0.23})
        st.caption("○ India-locked cutoff · ◆ Best on test sample · Dashed line shows the shared cutoff.")
        st.plotly_chart(figure, key="external_cutoff_curves", config={"displaylogo": False})


def render_scorecard(released, share, panel):
    highlights = panel == "scorecard"
    site_names = HIGHLIGHT_SITES if highlights else ALL_SCORECARD_SITES
    metric_control, cutoff_control = st.columns([1, 2])
    metric = metric_control.selectbox("Metric", tuple(SCORECARD_METRICS),
                                      format_func=lambda item: SCORECARD_METRICS[item][0], key="scorecard_metric")
    cutoff_mode = select_cutoff(cutoff_control)
    use_best = cutoff_mode == "test_best"
    with share:
        params = {"panel": panel, "metric": metric}
        if use_best:
            params["cutoff"] = cutoff_mode
        copy_view(**params)

    metrics = pd.read_csv(BEST_CUTOFF_RESULTS) if use_best else scorecard_scores(released)
    table = metrics.pivot(index="site", columns="model", values=metric).loc[list(site_names), list(SCORECARD_MODELS)]
    table = table.rename(columns=SCORECARD_MODELS)
    table["Labeled test locations"] = metrics.loc[metrics.model.eq("A")].set_index("site").n.astype(int)
    if metric == "accuracy":
        table["Published result"] = published_comparisons(table.index, metrics)
    table.index = table.index.map(site_names)
    table = table.rename_axis("Study area").reset_index()

    _, number_format = SCORECARD_METRICS[metric]
    score_width = 107 if highlights or metric == "accuracy" else None
    if number_format == "localized" or metric == "cutoff":
        model_column = st.column_config.NumberColumn(format=number_format, width=score_width)
    else:
        model_column = st.column_config.ProgressColumn(format=number_format, min_value=0, max_value=1, width=score_width)
    columns = {
        **dict.fromkeys(SCORECARD_MODELS.values(), model_column),
        "Labeled test locations": st.column_config.NumberColumn(format="localized"),
    }
    if metric == "accuracy":
        columns["Published result"] = st.column_config.TextColumn("Published result", width=234)
    if highlights or metric == "accuracy":
        columns.update({
            "Study area": st.column_config.TextColumn(width=169),
            "Labeled test locations": st.column_config.NumberColumn("Test locations", format="localized", width=93),
        })
    specs = {**MODEL_MANIFEST["models"], "100k": {"training_rows": 100_000, "predictors": 15, "cutoff": 0.26}}
    for column, (model, label) in zip(st.columns(3), SCORECARD_MODELS.items()):
        spec = specs[model]
        locked_detail = "" if use_best else f" · India-locked cutoff {spec['cutoff']:.2f}"
        column.caption(f"**{label}** · {spec['training_rows']:,} Indian training rows · "
                       f"{spec['predictors']} predictor families{locked_detail}")
    if use_best:
        st.caption("Cutoffs maximize accuracy on each labeled test sample. Select Score cutoff to see them.")
    selection = {}
    if highlights:
        st.caption("Click a row to open its map. Select Benchmark highlights to return to this metric.")
        selection = {"selection_mode": "single-cell", "on_select": lambda: open_scorecard_site(list(site_names))}
    st.dataframe(
        table, width="stretch", height="auto" if highlights else 496, hide_index=True,
        key="scorecard_sites" if highlights else "all_scorecard_sites", column_config=columns, **selection,
    )
    if metric == "accuracy":
        st.caption("🟢 lists models above the reported accuracy figure. Yeoju uses Random Forest balanced accuracy. "
                   "Samples or validation protocols may differ.")
    if use_best:
        render_cutoff_curves(site_names, metrics)
    section = "where-our-scores-exceeded-the-listed-study-figure" if highlights else "all-site-scorecard"
    st.markdown(f"[See the test setups and score sources]({REPOSITORY}#{section})")


def cutoff_comparison_grid(site, models):
    left, right = models
    if right == "100k":
        grid = pd.read_csv(DATA / f"{site}_100k_grid_counts.csv", float_precision="round_trip")
        grid = grid.loc[grid.partner.eq(left)]
    else:
        grid = pd.read_csv(DATA / f"{site}_cutoff_grid_counts.csv", float_precision="round_trip")
        grid = grid.rename(columns={"a_cutoff": "left_cutoff", "e_cutoff": "right_cutoff",
                                    "a_only": "left_only", "e_only": "right_only"})
    return grid.set_index("policy")


def render_cutoff_comparison(site, models, metrics):
    left, right = models
    grid = cutoff_comparison_grid(site, models)
    policies = {SCORECARD_CUTOFFS[row.Index]: {left: row.left_cutoff, right: row.right_cutoff}
                for row in grid.itertuples()}
    left_label, right_label = f"{left} flags", f"{right} flags"
    coverage = pd.DataFrame({
        "Cutoff policy": grid.index.map(SCORECARD_CUTOFFS),
        left_label: (grid.left_only + grid.both) / grid.cells,
        right_label: (grid.right_only + grid.both) / grid.cells,
        "Both flag": grid.both / grid.cells,
    })
    st.dataframe(coverage, hide_index=True, width="stretch", key=f"{site}_grid_coverage",
                 column_config={col: st.column_config.NumberColumn(format="percent")
                                for col in (left_label, right_label, "Both flag")})
    st.caption(f"Shares use all {grid.cells.iloc[0]:,} mapped cells. Each model total includes cells flagged by both.")
    st.plotly_chart(make_agreement_map(site, policies, COMPARE_CUTOFFS), width="stretch",
                    key=f"{site}_cutoff_comparison", config={"displaylogo": False})
    st.caption("The maps show sampled previews. Best cutoffs were chosen on this site's labeled test sample.")
    render_map_downloads(site, models)
    download_comparison_summary(site, models, grid, metrics)


def download_comparison_summary(site, models, grid, metrics):
    locked = scorecard_scores(metrics)
    best = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip")
    fields = ["n", "actual_flood", "actual_dry", "accuracy", "roc_auc", "f1", "recall",
              "caught_flood", "missed_flood", "false_alarms"]
    summary = []
    for policy, results in (("locked", locked), ("test_best", best)):
        rows = results.loc[results.site.eq(site)].set_index("model").loc[list(models), fields]
        row = grid.loc[policy]
        model_totals = np.array([row.left_only + row.both, row.right_only + row.both])
        coverage = pd.DataFrame({
            "site": site, "study_area": STUDY_SITES[site], "cutoff_policy": SCORECARD_CUTOFFS[policy],
            "model": models, "cutoff": [row.left_cutoff, row.right_cutoff], "mapped_cells": int(row.cells),
            "flagged_cells": model_totals, "grid_percent_flagged": 100 * model_totals / row.cells,
            "both_flagged_cells": int(row.both), "grid_percent_both_flagged": 100 * row.both / row.cells,
        })
        summary.append(coverage.join(rows.reset_index(drop=True).rename(columns={"n": "test_locations"})))
    pair = "-".join(model.lower() for model in models)
    st.download_button("Download comparison summary CSV", data=pd.concat(summary).to_csv(index=False),
                       file_name=f"{site}_{pair}_cutoff_comparison.csv", mime="text/csv", on_click="ignore")


def render_cutoff_changes(site, model):
    models = MAP_PAIRS["a-100k" if model == "100k" else "ae"]
    grid = cutoff_comparison_grid(site, models)
    side = "left" if model == models[0] else "right"
    locked, best = grid.loc[["locked", "test_best"], f"{side}_cutoff"].tolist()
    flagged = grid[f"{side}_only"] + grid.both
    # On one score grid, changing the threshold can only add cells or remove cells.
    change = int(flagged.loc["test_best"] - flagged.loc["locked"])
    cells = int(grid.loc["locked", "cells"])
    counts = [max(change, 0), max(-change, 0)]
    summary = pd.DataFrame({"Change": ["Newly flagged", "No longer flagged"], "Cells": counts,
                            "Share of grid": np.array(counts) / cells})
    st.caption(f"India-locked cutoff **{locked:g}** → Best on test sample **{best:g}**")
    st.dataframe(summary, hide_index=True, width="stretch", key="cutoff_changes_summary", column_config={
        "Cells": st.column_config.NumberColumn(format="localized"),
        "Share of grid": st.column_config.NumberColumn(format="percent"),
    })
    st.caption(f"Shares use all {cells:,} mapped cells. The map shows a sampled preview.")
    st.plotly_chart(make_cutoff_change_map(site, model, locked, best), width="stretch",
                    key="cutoff_changes_map", config={"displaylogo": False})
    st.link_button(f"Download {MODEL_LABELS[model]} score GeoTIFF", raster_download(site, model))


def render_sites():
    # Retain controls while their panel is hidden.
    for key, default in comparison_defaults().items():
        st.session_state[key] = st.session_state.get(key, default)
    st.title("Flood susceptibility")
    mode, share = st.columns([3, 1], vertical_alignment="center")
    with mode:
        comparison = st.radio("Comparison view", ("Study area", *SCORECARD_PANELS.values()),
                              horizontal=True, label_visibility="collapsed", key="comparison_view")
    metrics = read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"])
    metrics = metrics.loc[metrics.model.isin(("A", "E"))]
    for panel, label in SCORECARD_PANELS.items():
        if comparison == label:
            render_scorecard(metrics, share, panel)
            return

    site_control, cutoff_control = st.columns([1, 2])
    if st.session_state.study_area not in STUDY_SITES:
        st.session_state.study_area = next(iter(STUDY_SITES))
    site = site_control.selectbox("Study area", list(STUDY_SITES), format_func=STUDY_SITES.__getitem__, key="study_area")
    view = st.radio("Map view", MAP_VIEWS, horizontal=True, key="map_view",
                    format_func=lambda name: "Swipe" if name == "A/E swipe" else name)
    if view == COMPARE_CUTOFFS and cutoff_control.toggle("Show what changed", key="show_cutoff_changes"):
        model = st.radio("Model for cutoff changes", list(MODEL_LABELS), horizontal=True,
                         format_func=MODEL_LABELS.__getitem__, key="cutoff_change_model")
        with share:
            copy_view(site=site, map=view, change=model)
        st.subheader(STUDY_SITES[site])
        render_cutoff_changes(site, model)
        return

    if view == "Show test errors" and cutoff_control.toggle("Show cutoff changes", key="show_test_cutoff_changes"):
        model = st.radio("Model for test point changes", list(MODEL_LABELS), horizontal=True,
                         format_func=MODEL_LABELS.__getitem__, key="test_cutoff_change_model")
        params = {"site": site, "map": view, "error_change": model}
        if st.session_state.test_cutoff_change_type != ALL_TEST_CHANGES:
            params["change_type"] = st.session_state.test_cutoff_change_type
        with share:
            copy_view(**params)
        st.subheader(STUDY_SITES[site])
        sweep = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip")
        row = sweep.loc[sweep.site.eq(site) & sweep.model.eq(model)].iloc[0]
        cutoff_caption = (f"India-locked cutoff **{row.locked_cutoff:g}** → Best on test sample **{row.cutoff:g}** "
                          f"· {int(row.n):,} labeled test points")
        render_test_cutoff_changes(site, model, cutoff_caption)
        return

    pair = "ae"
    if view in PAIR_MAP_VIEWS:
        baseline_control, pair_control = st.columns([1, 2], vertical_alignment="center")
        if baseline_control.toggle("Include Extra Trees 100k", key="show_100k_maps"):
            pair = pair_control.selectbox("Map pair", list(MAP_PAIRS),
                                         format_func=lambda key: " / ".join(MODEL_LABELS[m] for m in MAP_PAIRS[key]),
                                         key="map_pair")
    models = MAP_PAIRS[pair]
    share_params = {"site": site, "map": view}
    if pair != "ae":
        share_params["pair"] = pair
    if view == COMPARE_CUTOFFS:
        with share:
            copy_view(**share_params)
        st.subheader(STUDY_SITES[site])
        render_cutoff_comparison(site, models, metrics)
        return

    cutoff_mode = select_cutoff(cutoff_control) if pair == "ae" or view == "Show test errors" else "locked"
    use_best = cutoff_mode == "test_best"
    if use_best:
        share_params["cutoff"] = cutoff_mode
    if view == "Show test errors":
        who = st.session_state.error_model_filter
        if who.startswith("Only ") and who.removeprefix("Only ") not in models:
            st.session_state.error_model_filter = "All errors"
        share_params.update(model=st.session_state.error_model_filter,
                            missed=int(st.session_state.show_missed_floods),
                            alarms=int(st.session_state.show_false_alarms))
    with share:
        copy_view(**share_params)

    if pair != "ae":
        metrics = scorecard_scores(metrics)
    locked = metrics.loc[metrics.site.eq(site)].set_index("model").loc[list(models)]
    rows = locked
    if use_best:
        sweep = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip")
        rows = sweep.loc[sweep.site.eq(site)].set_index("model").loc[locked.index]
    cutoffs = rows.cutoff.to_dict()
    st.subheader(STUDY_SITES[site])
    basis = "Chosen on this site’s labeled test sample." if use_best else "Chosen on Indian holdouts."
    active_cutoffs = " · ".join(f"{MODEL_LABELS[name]} cutoff **{cutoff:g}**" for name, cutoff in cutoffs.items())
    st.caption(f"{active_cutoffs} · {basis}")
    cards = st.columns(4)
    for column, (model, row) in zip(cards, rows.iterrows()):
        change = f"{100 * (row.accuracy - locked.loc[model, 'accuracy']):+.2f} pp vs locked" if use_best else None
        column.metric(f"{MODEL_LABELS[model]} accuracy", f"{row.accuracy:.2%}", delta=change, border=True)
    cards[2].metric("Labeled test locations", f"{int(rows.n.iloc[0]):,}", border=True)
    render_raster_map(site, view, cutoffs, cutoff_mode, cards[3])

    st.subheader("Test metrics")
    if site == "oman":
        st.caption("Oman test metrics use 82 Sentinel-1 locations from 19 April 2024.")
    table = pd.DataFrame({
        "Score cutoff": rows.cutoff,
        "Accuracy": rows.accuracy,
        "ROC-AUC": rows.roc_auc,
        "Flood F1": rows.f1,
        "Flood recall": rows.recall,
        "Floods caught": [f"{int(row.caught_flood):,} / {int(row.actual_flood):,}" for row in rows.itertuples()],
        "Missed floods": rows.missed_flood.astype(int),
        "False alarms": [f"{int(row.false_alarms):,} / {int(row.actual_dry):,}" for row in rows.itertuples()],
    }).rename(index=MODEL_LABELS)
    st.dataframe(
        table, width="stretch",
        column_config={
            "Score cutoff": st.column_config.NumberColumn(format="%.5f" if use_best else "%.2f"),
            "Accuracy": st.column_config.NumberColumn(format="percent"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
            "Flood F1": st.column_config.NumberColumn(format="%.3f"),
            "Flood recall": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.caption("Accuracy and error counts describe the labeled test sample.")
    st.markdown(f"[See the comparison with published studies]({REPOSITORY}#all-site-scorecard)")


def render_map_downloads(site, models=("A", "E")):
    downloads = st.columns(2)
    for column, name in zip(downloads, models, strict=True):
        column.link_button(f"Download {MODEL_LABELS[name]} GeoTIFF", raster_download(site, name), width="stretch")


def render_raster_map(site, view, cutoffs, cutoff_mode, cell_card):
    include_baseline = "100k" in cutoffs
    cells = external_map_region(site)["models"]["A"]["valid_pixels"]
    cell_card.metric("Mapped cells per model", f"{cells:,}", border=True)
    render_map_downloads(site, cutoffs)
    if view == "Published figure":
        if include_baseline:
            st.image(FIGURES / f"extra_trees_100k_{site}.png", width="stretch")
        else:
            if cutoff_mode == "test_best":
                st.caption("The published figure uses the India-locked cutoffs.")
            st.image(FIGURES / f"ae_external_{site}.png", width="stretch")
    elif view == "A/E swipe":
        st.caption("Drag the divider to reveal each model. Click a cell to see both scores and flood flags. "
                   "The map uses sampled previews. Gray cells are masked.")
        render_swipe_map(site, load_preview(site, include_baseline), cutoffs)
    elif view == "Show test errors":
        render_test_errors(site, cutoff_mode, tuple(cutoffs))
    else:
        st.plotly_chart(make_map(site, view, cutoffs), width="stretch", key="external_map",
                        config={"displaylogo": False})
        st.caption("Hover for scores and drag to zoom. The browser view samples the score raster. Gray areas are masked.")


if __name__ == "__main__":
    render_sites()
