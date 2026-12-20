"""Inspect labeled test locations misclassified by the selected pair."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import DATA, MODEL_LABELS

ERROR_TYPES = (
    (True, "Missed floods", "#B74823", "#FF9D72"),
    (False, "False alarms", "#12578D", "#7EC3F1"),
)
LABELS = {True: "Flood", False: "Dry"}
ERROR_MODELS = ("All errors", "Only A", "Only E", "Only 100k", "Both")


@st.cache_data(show_spinner=False)
def load_test_errors(site, cutoff_mode="locked", models=("A", "E")):
    suffix = "_test_best" if cutoff_mode == "test_best" else ""
    with np.load(DATA / f"test_errors_{site}.npz", allow_pickle=False) as archive:
        flood = archive["flood"]
        calls = {model: archive[f"{model}{suffix}"] for model in models}
        errors = np.logical_or.reduce([flood != call for call in calls.values()])
        points = {"lon": archive["lon"], "lat": archive["lat"], "flood": flood, **calls}
        return {key: values[errors] for key, values in points.items()}


def point_map_layout(lon, lat, dark):
    center = {"lon": (lon.min() + lon.max()) / 2, "lat": (lat.min() + lat.max()) / 2}
    cosine = np.cos(np.deg2rad(center["lat"]))
    span = max(np.ptp(lon) * cosine, np.ptp(lat), 0.01)
    return {"style": "carto-darkmatter" if dark else "carto-positron",
            "center": center, "zoom": np.log2(205 * cosine / span)}


def render_test_errors(site, cutoff_mode, models):
    data = load_test_errors(site, cutoff_mode, models)
    lon, lat, flood = data["lon"], data["lat"], data["flood"]
    st.caption("Markers show labeled test points misclassified at the selected cutoffs.")
    left, right = models
    left_wrong = data[left] != flood
    right_wrong = data[right] != flood
    by_model = {
        "All errors": left_wrong | right_wrong,
        f"Only {left}": left_wrong & ~right_wrong,
        f"Only {right}": right_wrong & ~left_wrong,
        "Both": left_wrong & right_wrong,
    }
    choice = st.radio("Who got it wrong?", list(by_model), horizontal=True, key="error_model_filter")
    model_errors = by_model[choice]
    with st.container(horizontal=True, gap="medium"):
        show_misses = st.checkbox(f"Missed floods ({(model_errors & flood).sum():,})", key="show_missed_floods")
        show_alarms = st.checkbox(f"False alarms ({(model_errors & ~flood).sum():,})", key="show_false_alarms")
        download = st.empty()
    if not (show_misses or show_alarms):
        st.caption("Turn on an error type to see its points.")
        return

    dark = st.context.theme.type == "dark"
    figure = go.Figure()
    visible = np.zeros(len(flood), dtype=bool)
    for (actual, label, light_color, dark_color), enabled in zip(ERROR_TYPES, (show_misses, show_alarms)):
        mask = model_errors & (flood == actual)
        if enabled and mask.any():
            visible |= mask
            figure.add_trace(go.Scattermap(
                lon=lon[mask], lat=lat[mask], customdata=np.flatnonzero(mask),
                mode="markers", name=label,
                marker={"color": dark_color if dark else light_color, "size": 4 if len(lon) > 10000 else 9},
                selected={"marker": {"opacity": 1, "size": 13}},
                unselected={"marker": {"opacity": 0.8}},
                hovertemplate=f"{label}<br>%{{lat:.5f}}°, %{{lon:.5f}}°<extra></extra>",
            ))
    if not visible.any():
        st.caption("No test points match these filters.")
        return

    export = pd.DataFrame({
        "latitude": lat[visible],
        "longitude": lon[visible],
        "reference_label": np.where(flood[visible], LABELS[True], LABELS[False]),
        **{f"model_{model.lower()}_prediction": np.where(data[model][visible], LABELS[True], LABELS[False])
           for model in models},
    })
    pair_suffix = f"_{left.lower()}-100k" if right == "100k" else ""
    with download:
        suffix = "_best_cutoff" if cutoff_mode == "test_best" else ""
        st.download_button(
            "Download CSV", data=export.to_csv(index=False), file_name=f"{site}_test_errors{pair_suffix}{suffix}.csv",
            mime="text/csv", on_click="ignore",
        )

    detail = st.empty()
    figure.update_layout(
        map=point_map_layout(lon, lat, dark),
        height=460, margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"orientation": "h", "x": 0.02, "y": 0.99, "itemclick": False, "itemdoubleclick": False},
        showlegend=True, uirevision=site, clickmode="event+select",
    )
    policy_suffix = "_best" if cutoff_mode == "test_best" else ""
    key = f"error_points_{site}{pair_suffix}{policy_suffix}"
    selection = st.plotly_chart(
        figure, width="stretch", key=key, on_select="rerun",
        selection_mode="points", config={"displaylogo": False},
    )
    points = selection["selection"]["points"]
    index = int(points[-1]["customdata"]) if points else None
    if index is None or not 0 <= index < len(visible) or not visible[index]:
        detail.markdown("Click a marker to see the reference label and both predictions.")
    else:
        predictions = " · ".join(f"**{MODEL_LABELS[model]}** {LABELS[data[model][index]]}" for model in models)
        detail.markdown(f"**Reference label** {LABELS[flood[index]]} · {predictions} · {lat[index]:.5f}°, {lon[index]:.5f}°")
