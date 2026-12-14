"""Compare the frozen India-trained models across the four external sites."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.comparison_share import copy_view
from dashboard.data_sources import (
    DATA, EXTERNAL_MAPS, FIGURES, MODEL_MANIFEST, REPOSITORY, SITES, TRANSFER,
    raster_download, read_csv,
)
from dashboard.site_errors import ERROR_MODELS, render_test_errors
from dashboard.swipe_map import render_swipe_map

AGREEMENT_LABELS = ("Neither", "A only", "E only", "Both")
AGREEMENT_COLORS = ("#DCE6EC", "#CF6625", "#177F83", "#342458")
MAP_VIEWS = ("Scores", "A/E swipe", "Cutoff agreement", "Show test errors", "Published figure")
SCORECARD_METRICS = {
    "accuracy": ("Accuracy", "percent"),
    "roc_auc": ("ROC-AUC", "%.3f"),
    "f1": ("Flood F1", "%.3f"),
    "recall": ("Flood recall", "percent"),
    "caught_flood": ("Floods caught", "localized"),
    "missed_flood": ("Missed floods", "localized"),
    "false_alarms": ("False alarms", "localized"),
}
PUBLISHED_RESULTS = {
    "laos": "95.70% accuracy",
    "yeoju": "84.93% balanced accuracy",
    "england": "80.00% accuracy",
    "sao_paulo": "72.48% accuracy",
}


@st.cache_data(show_spinner=False)
def load_preview(site):
    with np.load(DATA / f"{site}.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in ("lon", "lat", "A", "E")}


def make_map(site, view):
    preview = load_preview(site)
    coords = {"x": preview["lon"], "y": preview["lat"]}
    region = EXTERNAL_MAPS["regions"][site]
    models = MODEL_MANIFEST["models"]
    west, south, east, north = region["bbox"]
    ratio = 1 / np.cos(np.deg2rad((south + north) / 2))
    if view == "Scores":
        titles = tuple(f"Model {name} · {models[name]['predictors']} predictor families" for name in ("A", "E"))
        figure = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.08,
                               subplot_titles=titles)
        for column, name in enumerate(("A", "E"), start=1):
            figure.add_trace(go.Heatmap(
                **coords, z=preview[name], coloraxis="coloraxis", hoverongaps=False,
                hovertemplate=f"Model {name}: %{{z:.3f}}<br>%{{y:.4f}}°, %{{x:.4f}}°<extra></extra>",
            ), row=1, col=column)
        figure.update_layout(coloraxis={
            "colorscale": "YlOrRd", "cmin": 0, "cmax": 1,
            "colorbar": {"title": "Score", "len": 0.8, "thickness": 14},
        })
        figure.update_xaxes(matches="x", row=1, col=2)
    else:
        a, e = preview["A"], preview["E"]
        a_cutoff = models["A"]["cutoff"]
        e_cutoff = models["E"]["cutoff"]
        flags = (a > a_cutoff).astype(float) + 2 * (e > e_cutoff)
        flags[~np.isfinite(a) | ~np.isfinite(e)] = np.nan
        scale = [(edge, color) for index, color in enumerate(AGREEMENT_COLORS)
                 for edge in (index / 4, (index + 1) / 4)]
        figure = go.Figure(go.Heatmap(
            **coords, z=flags, zmin=-0.5, zmax=3.5, colorscale=scale, hoverongaps=False,
            colorbar={"tickmode": "array", "tickvals": list(range(4)), "ticktext": AGREEMENT_LABELS,
                      "thickness": 14},
            customdata=np.stack((a, e), axis=-1),
            hovertemplate=(
                "A: %{customdata[0]:.3f}<br>E: %{customdata[1]:.3f}"
                "<br>%{y:.4f}°, %{x:.4f}°<extra></extra>"
            ),
        ))

    figure.update_xaxes(range=[west, east], title_text="Longitude", tickformat=".2f", constrain="domain",
                        showgrid=False, zeroline=False)
    figure.update_yaxes(range=[south, north], tickformat=".2f", constrain="domain",
                        showgrid=False, zeroline=False)
    figure.update_layout(
        yaxis={"scaleanchor": "x", "scaleratio": ratio, "title": "Latitude"},
        margin={"l": 48, "r": 24, "t": 50 if view == "Scores" else 15, "b": 42},
        height=470, dragmode="zoom",
        plot_bgcolor="#E7EDF2", font={"color": "#334C60"}, uirevision=f"{site}-{view}",
    )
    return figure


def comparison_defaults():
    query = st.query_params

    def choice(key, options):
        value = query.get(key)
        return value if value in options else next(iter(options))

    return {
        "comparison_view": "Four-site scorecard" if query.get("panel") == "scorecard" else "Study area",
        "scorecard_metric": choice("metric", SCORECARD_METRICS),
        "study_area": choice("site", SITES),
        "map_view": choice("map", MAP_VIEWS),
        "error_model_filter": choice("model", ERROR_MODELS),
        "show_missed_floods": query.get("missed") != "0",
        "show_false_alarms": query.get("alarms") != "0",
    }


def open_scorecard_site(sites):
    cells = st.session_state.scorecard_sites["selection"]["cells"]
    if cells:
        st.session_state.study_area = sites[cells[0][0]]
        st.session_state.comparison_view = "Study area"


def render_scorecard(metrics, share):
    metric = st.selectbox("Metric", tuple(SCORECARD_METRICS),
                          format_func=lambda item: SCORECARD_METRICS[item][0], key="scorecard_metric", width=240)
    with share:
        copy_view(panel="scorecard", metric=metric)

    table = metrics.pivot(index="site", columns="model", values=metric).loc[list(SITES), ["A", "E"]]
    table = table.rename(columns={"A": "Model A", "E": "Model E"})
    table["Labeled test locations"] = metrics.loc[metrics.model.eq("A")].set_index("site").n.astype(int)
    if metric == "accuracy":
        table["Published result"] = table.index.map(PUBLISHED_RESULTS)
    sites = table.index.tolist()
    table.index = table.index.map(SITES)
    table = table.rename_axis("Study area").reset_index()

    _, number_format = SCORECARD_METRICS[metric]
    if number_format == "localized":
        model_column = st.column_config.NumberColumn(format=number_format)
    else:
        model_column = st.column_config.ProgressColumn(format=number_format, min_value=0, max_value=1)
    st.caption("Click a row to open its map. Select Four-site scorecard to return to this metric.")
    st.dataframe(
        table, width="stretch", hide_index=True, key="scorecard_sites",
        selection_mode="single-cell", on_select=lambda: open_scorecard_site(sites),
        column_config={
            "Model A": model_column, "Model E": model_column,
            "Labeled test locations": st.column_config.NumberColumn(format="localized"),
        },
    )
    if metric == "accuracy":
        st.caption("Published results use the papers’ own samples or validation protocols.")
    st.markdown(f"[See the test setups and published sources]({REPOSITORY}#a-vs-e-vs-published-benchmarks)")


def render_sites():
    # Retain controls while their panel is hidden.
    for key, default in comparison_defaults().items():
        st.session_state[key] = st.session_state.get(key, default)
    st.title("Flood susceptibility")
    st.write("Compare the two Extra Trees models trained on 150,000 Indian samples across four external study areas.")
    mode, share = st.columns([3, 1], vertical_alignment="center")
    with mode:
        comparison = st.radio("Comparison view", ("Study area", "Four-site scorecard"),
                              horizontal=True, label_visibility="collapsed", key="comparison_view")
    metrics = read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"])
    metrics = metrics.loc[metrics.site.isin(SITES) & metrics.model.isin(("A", "E"))]
    if comparison == "Four-site scorecard":
        render_scorecard(metrics, share)
        return

    site_control, view_control = st.columns([1, 2.5])
    with site_control:
        site = st.selectbox("Study area", list(SITES), format_func=SITES.__getitem__, key="study_area")
    with view_control:
        view = st.radio("Map view", MAP_VIEWS, horizontal=True, key="map_view")

    share_params = {"site": site, "map": view}
    if view == "Show test errors":
        share_params.update(model=st.session_state.error_model_filter,
                            missed=int(st.session_state.show_missed_floods),
                            alarms=int(st.session_state.show_false_alarms))
    with share:
        copy_view(**share_params)

    rows = metrics.loc[metrics.site.eq(site)].set_index("model").loc[["A", "E"]]
    a, e = rows.loc["A"], rows.loc["E"]

    st.subheader(SITES[site])
    cards = st.columns(4)
    cards[0].metric("Model A accuracy", f"{a.accuracy:.2%}", border=True)
    cards[1].metric("Model E accuracy", f"{e.accuracy:.2%}", border=True)
    cards[2].metric("Labeled test locations", f"{int(a.n):,}", border=True)
    cells = EXTERNAL_MAPS["regions"][site]["models"]["A"]["valid_pixels"]
    cards[3].metric("Mapped cells per model", f"{cells:,}", border=True)

    downloads = st.columns(2)
    for column, name in zip(downloads, ("A", "E")):
        column.link_button(f"Download Model {name} GeoTIFF", raster_download(site, name), width="stretch")

    if view == "Published figure":
        st.image(FIGURES / f"ae_external_{site}.png", width="stretch")
    elif view == "A/E swipe":
        st.caption("Drag the divider to reveal each model. Click a cell to see both scores and flood flags. "
                   "The map uses sampled previews. Gray cells are masked.")
        render_swipe_map(site, load_preview(site))
    elif view == "Show test errors":
        render_test_errors(site)
    else:
        st.plotly_chart(make_map(site, view), width="stretch", key="external_map",
                        config={"displaylogo": False})
        st.caption("Hover for scores and drag to zoom. The browser view samples the score raster. Gray areas are masked.")
    if view == "Cutoff agreement":
        cutoffs = MODEL_MANIFEST["models"]
        st.caption(f"A flags cells with scores above {cutoffs['A']['cutoff']:.2f}. "
                   f"E flags cells with scores above {cutoffs['E']['cutoff']:.2f}.")

    st.subheader("Benchmark metrics")
    table = pd.DataFrame({
        "Accuracy": rows.accuracy,
        "ROC-AUC": rows.roc_auc,
        "Flood F1": rows.f1,
        "Flood recall": rows.recall,
        "Floods caught": [f"{int(row.caught_flood):,} / {int(row.actual_flood):,}" for row in rows.itertuples()],
        "Missed floods": rows.missed_flood.astype(int),
        "False alarms": [f"{int(row.false_alarms):,} / {int(row.actual_dry):,}" for row in rows.itertuples()],
        "Locked cutoff": rows.cutoff,
    }).rename(index={"A": "Model A", "E": "Model E"})
    st.dataframe(
        table, width="stretch",
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="percent"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
            "Flood F1": st.column_config.NumberColumn(format="%.3f"),
            "Flood recall": st.column_config.NumberColumn(format="percent"),
            "Locked cutoff": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        "Accuracy and error counts describe the labeled test sample. "
        "The mapped cells use historical predictor layers across the study area."
    )
    st.markdown(f"[See the comparison with published studies]({REPOSITORY}#a-vs-e-vs-published-benchmarks)")
