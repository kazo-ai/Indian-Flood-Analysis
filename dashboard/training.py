"""Explore the 150,000 Indian training rows used by Models A and E."""

from math import log2
from time import monotonic

import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import DATA, read_csv


ROSTER = DATA / "india_training_events.csv"
FRAME_SECONDS = 1.6
PANEL_HEIGHT = 420


def reset_map():
    st.session_state.training_event = None
    st.session_state.training_table_revision = st.session_state.get("training_table_revision", 0) + 1


def stop_expansion():
    st.session_state.training_replay_start = None
    st.session_state.training_replay_step = None


def show_overview():
    stop_expansion()
    reset_map()


def toggle_expansion(stage_count):
    state = st.session_state
    if state.get("training_replay_start") is not None:
        state.training_replay_start = None
    else:
        step = state.get("training_replay_step")
        if step is None or step == stage_count - 1:
            step = 0
        state.training_replay_start = monotonic() - FRAME_SECONDS * step
        state.training_stage = 0
        reset_map()


def select_pin():
    points = st.session_state.training_map["selection"]["points"]
    if points:
        reset_map()
        st.session_state.training_event = points[-1]["customdata"][0]
        st.session_state.training_replay_start = None


def select_cell(key, event_ids):
    cells = st.session_state[key]["selection"]["cells"]
    if cells:
        st.session_state.training_event = event_ids[cells[-1][0]]
        st.session_state.training_replay_start = None


def render_event_map(events, overview, selected):
    west, east = overview.longitude.min(), overview.longitude.max()
    south, north = overview.latitude.min(), overview.latitude.max()
    span = max(east - west, north - south, 0.5)
    center = {"lon": (west + east) / 2, "lat": (south + north) / 2}
    zoom = min(8.5, log2(180 / span))
    colors = "#147078"
    if selected is not None:
        center = {"lon": selected.longitude, "lat": selected.latitude}
        zoom = 9
        colors = ["#B45128" if event == selected.event else "#147078" for event in events.event]
    figure = go.Figure(go.Scattermap(
        lon=events.longitude.tolist(),
        lat=events.latitude.tolist(),
        mode="markers",
        marker={"size": 13, "color": colors},
        text=events.study_area.tolist(),
        customdata=events[["event", "label_window", "flood", "non_flood"]].values.tolist(),
        hovertemplate=(
            "<b>%{text}</b><br>%{customdata[1]}<br>"
            "Flood %{customdata[2]:,d} · Dry %{customdata[3]:,d}<extra></extra>"
        ),
    ))
    figure.update_layout(
        map={"style": "carto-positron", "center": center, "zoom": zoom},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=PANEL_HEIGHT,
        uirevision=(selected.event if selected is not None else "overview") + "|" + "|".join(overview.event),
    )
    st.plotly_chart(figure, key="training_map", on_select=select_pin, selection_mode="points",
                    config={"displaylogo": False})
    if selected is not None:
        st.markdown(f"**{selected.study_area}** · {selected.label_window}  \n"
                    f"{selected.flood:,} flood samples · {selected.non_flood:,} dry samples")
        st.caption(f"Sample center {selected.latitude:.4f}° N, {selected.longitude:.4f}° E · {selected.label_source}")


def render_explorer(events, roster_size, stages, stage, playing):
    state = st.session_state
    start = state.get("training_replay_start")
    if playing != (start is not None):
        st.rerun()
    if start is not None:
        step = int((monotonic() - start) / FRAME_SECONDS)
        state.training_replay_step = min(step, len(stages) - 1)
        if step >= len(stages):
            state.training_replay_start = None
            st.rerun()

    step = state.get("training_replay_step")
    if step is not None:
        cutoff = stages[step]
        visible = events.loc[events.stage_rows.le(cutoff)]
        st.caption(f"Expansion stage {step + 1} of {len(stages)} · {cutoff:,} cumulative training rows")
    else:
        visible = events.loc[events.stage_rows.eq(stage)] if stage else events

    if visible.empty:
        st.info("No event groups match these filters.")
        return
    match = visible.loc[visible.event.eq(state.get("training_event"))]
    selected = None if match.empty else match.iloc[0]
    st.caption(f"{len(visible)} of {roster_size} event groups · {visible.rows.sum():,} training rows")
    st.caption("Select a table cell or map pin to focus an event. Pins mark the median sample coordinates.")

    map_col, table_col = st.columns(2)
    with map_col:
        render_event_map(visible, events if step is not None else visible, selected)
    with table_col:
        display = visible[["study_area", "label_window", "flood", "non_flood", "label_source", "stage_rows", "rows"]]
        display = display.assign(Year=visible.label_window.str[:4])
        key = f"training_table_{state.get('training_table_revision', 0)}"
        st.dataframe(
            display.rename(columns={
                "study_area": "Study area", "label_window": "Label date or window", "label_source": "Label source",
                "stage_rows": "Stage total", "rows": "Training rows", "flood": "Flood rows", "non_flood": "Dry rows",
            }),
            column_order=("Study area", "Year", "Flood rows", "Dry rows"),
            column_config={
                "Study area": st.column_config.TextColumn(width=174),
                "Year": st.column_config.TextColumn(width=60),
                "Flood rows": st.column_config.NumberColumn("Flood", width=68),
                "Dry rows": st.column_config.NumberColumn("Dry", width=68),
            },
            height=PANEL_HEIGHT, hide_index=True, key=key,
            selection_mode="single-cell", on_select=lambda: select_cell(key, visible.event.tolist()),
        )
        st.download_button("Download shown events (CSV)", visible.to_csv(index=False), ROSTER.name, "text/csv",
                           on_click="ignore")


def render_training():
    st.title("150k India study")
    st.write(
        "Models A and E trained on the same Indian samples. Training began with four event "
        "groups and expanded in six stages. An event group identifies a flood window and a sampled area."
    )
    roster = read_csv(ROSTER)
    cards = st.columns(4)
    cards[0].metric("Event groups", f"{len(roster):,}", border=True)
    cards[1].metric("Training rows", f"{roster.rows.sum():,}", border=True)
    cards[2].metric("Flood rows", f"{roster.flood.sum():,}", border=True)
    cards[3].metric("Dry rows", f"{roster.non_flood.sum():,}", border=True)

    st.subheader("Training event inventory")
    stages = sorted(roster.stage_rows.unique())
    stage_options = {0: "All stages", 32_000: "Original 32,000 rows"}
    stage_options.update({size: f"Added at {size:,} cumulative rows" for size in stages if size != 32_000})
    source_groups = roster.label_source.str.split(" (DFO ", n=1, regex=False).str[0]
    playing = st.session_state.get("training_replay_start") is not None
    with st.sidebar:
        st.header("Training controls")
        query = st.text_input("Find a place or year", placeholder="e.g. Assam 2020", key="training_query")
        stage = st.selectbox("Expansion stage", list(stage_options), format_func=stage_options.get,
                             key="training_stage", on_change=stop_expansion)
        source = st.selectbox("Label source", ["All sources", *sorted(source_groups.unique())], key="training_source")
        st.button("Pause expansion" if playing else "Play expansion", key="training_play", on_click=toggle_expansion,
                  args=(len(stages),), width="stretch")
        st.button("Map overview", key="training_overview", on_click=show_overview, width="stretch")

    matches = roster.stage_rows.notna()
    if source != "All sources":
        matches &= source_groups.eq(source)
    search_text = (roster.study_area + " " + roster.label_window).str.casefold()
    for term in query.casefold().split():
        matches &= search_text.str.contains(term, regex=False)
    explorer = st.fragment(render_explorer, run_every=FRAME_SECONDS if playing else None)
    explorer(roster.loc[matches], len(roster), stages, stage, playing)
