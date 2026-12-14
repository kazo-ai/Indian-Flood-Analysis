"""Inspect labeled test locations misclassified by either released model."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import DATA

ERROR_TYPES = (
    (True, "Missed floods", "#B74823"),
    (False, "False alarms", "#12578D"),
)
LABELS = {True: "Flood", False: "Dry"}


@st.cache_data(show_spinner=False)
def load_test_errors(site):
    with np.load(DATA / f"test_errors_{site}.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def render_test_errors(site):
    data = load_test_errors(site)
    lon, lat, flood = data["lon"], data["lat"], data["flood"]
    st.caption("Markers show labeled test points where either model made an error at its locked cutoff.")
    with st.container(horizontal=True, gap="medium"):
        show_misses = st.checkbox(f"Missed floods ({int(flood.sum()):,})", True, key="show_missed_floods")
        show_alarms = st.checkbox(f"False alarms ({int((~flood).sum()):,})", True, key="show_false_alarms")
    if not (show_misses or show_alarms):
        st.caption("Turn on an error type to see its points.")
        return

    detail = st.empty()
    figure = go.Figure()
    visible = np.zeros(len(flood), dtype=bool)
    for (actual, label, color), enabled in zip(ERROR_TYPES, (show_misses, show_alarms)):
        if enabled:
            mask = flood == actual
            visible |= mask
            figure.add_trace(go.Scattermap(
                lon=lon[mask], lat=lat[mask], customdata=np.flatnonzero(mask),
                mode="markers", name=label, marker={"color": color, "size": 4 if len(lon) > 10000 else 9},
                selected={"marker": {"opacity": 1, "size": 13}},
                unselected={"marker": {"opacity": 0.8}},
                hovertemplate=f"{label}<br>%{{lat:.5f}}°, %{{lon:.5f}}°<extra></extra>",
            ))
    center = {"lon": (lon.min() + lon.max()) / 2, "lat": (lat.min() + lat.max()) / 2}
    cosine = np.cos(np.deg2rad(center["lat"]))
    span = max(np.ptp(lon) * cosine, np.ptp(lat), 0.01)
    figure.update_layout(
        map={"style": "carto-positron", "center": center, "zoom": np.log2(205 * cosine / span)},
        height=460, margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"orientation": "h", "x": 0.02, "y": 0.99, "itemclick": False, "itemdoubleclick": False},
        showlegend=True, uirevision=site, clickmode="event+select",
    )
    selection = st.plotly_chart(
        figure, width="stretch", key=f"error_points_{site}", on_select="rerun",
        selection_mode="points", config={"displaylogo": False},
    )
    points = selection["selection"]["points"]
    index = int(points[-1]["customdata"]) if points else None
    if index is None or not visible[index]:
        detail.markdown("Click a marker to see the reference label and both predictions.")
    else:
        detail.markdown(
            f"**Reference label** {LABELS[flood[index]]} · "
            f"**Model A** {LABELS[data['A'][index]]} · **Model E** {LABELS[data['E'][index]]} "
            f"· {lat[index]:.5f}°, {lon[index]:.5f}°"
        )
