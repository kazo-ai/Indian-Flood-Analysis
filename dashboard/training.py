"""Explore the 150,000 Indian training rows used by Models A and E."""

from math import log2
from time import monotonic

import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import DATA, read_csv


ROSTER = DATA / "india_training_events.csv"
FRAME_SECONDS = 1.6
MAP_HEIGHT = 510
ADDED_PIN_COLOR = "#B45128"
EARLIER_PIN_COLOR = "#606D7B"
FOCUSED_PIN_COLOR = "#6944A2"


def reset_map():
    st.session_state.training_event = None
    st.session_state.training_table_revision = st.session_state.get("training_table_revision", 0) + 1


def stop_expansion():
    st.session_state.training_replay_start = None


def show_overview():
    stop_expansion()
    reset_map()


def toggle_expansion(stages):
    state = st.session_state
    if state.get("training_replay_start") is not None:
        stop_expansion()
    else:
        step = 0 if state.training_stage == stages[-1] else stages.index(state.training_stage)
        state.training_replay_start = monotonic() - FRAME_SECONDS * step
        reset_map()


def expansion_step():
    return int((monotonic() - st.session_state.training_replay_start) / FRAME_SECONDS)


def render_stage_label(stages, stage, playing):
    if playing:
        step = expansion_step()
        if step >= len(stages) and stage == stages[-1]:
            stop_expansion()
            st.rerun()
        if stage != stages[min(step, len(stages) - 1)]:
            st.rerun()
    st.caption(f"Stage {stages.index(stage) + 1} of {len(stages)} · {stage:,} cumulative training rows")


def select_pin():
    points = st.session_state.training_map["selection"]["points"]
    if points:
        reset_map()
        st.session_state.training_event = points[-1]["customdata"][0]
        stop_expansion()


def select_cell(key, event_ids):
    cells = st.session_state[key]["selection"]["cells"]
    if cells:
        st.session_state.training_event = event_ids[cells[-1][0]]
        stop_expansion()


def render_event_map(events, overview, stage, selected):
    west, east = overview.longitude.min(), overview.longitude.max()
    south, north = overview.latitude.min(), overview.latitude.max()
    span = max(east - west, north - south, 0.5)
    center = {"lon": (west + east) / 2, "lat": (south + north) / 2}
    zoom = min(8.5, log2(180 / span))
    added = events.stage_rows.eq(stage)
    colors = added.map({True: ADDED_PIN_COLOR, False: EARLIER_PIN_COLOR})
    sizes = added.map({True: 16, False: 11})
    pin_data = events[["event", "label_window", "flood", "non_flood"]].assign(
        stage_status=added.map({True: "Added this stage", False: "Earlier stage"}),
    )
    if selected is not None:
        center = {"lon": selected.longitude, "lat": selected.latitude}
        zoom = 9
        focused = events.event.eq(selected.event)
        colors.loc[focused] = FOCUSED_PIN_COLOR
        sizes.loc[focused] = 20
    figure = go.Figure(go.Scattermap(
        lon=events.longitude.tolist(),
        lat=events.latitude.tolist(),
        mode="markers",
        marker={"size": sizes.tolist(), "color": colors.tolist()},
        text=events.study_area.tolist(),
        customdata=pin_data.values.tolist(),
        hovertemplate=(
            "<b>%{text}</b><br>%{customdata[1]}<br>"
            "Flood %{customdata[2]:,d} · Dry %{customdata[3]:,d}<br>%{customdata[4]}<extra></extra>"
        ),
    ))
    focus = selected.event if selected is not None else "overview"
    revision = st.session_state.get("training_table_revision", 0)
    figure.update_layout(
        map={"style": "carto-positron", "center": center, "zoom": zoom},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=MAP_HEIGHT,
        uirevision=f"{revision}|{focus}|" + "|".join(overview.event),
    )
    st.plotly_chart(figure, key="training_map", on_select=select_pin, selection_mode="points",
                    config={"displaylogo": False})


def render_explorer(visible, overview, roster_size, stage):
    if visible.empty:
        st.info("No event groups match these filters.")
        return
    match = visible.loc[visible.event.eq(st.session_state.get("training_event"))]
    selected = None if match.empty else match.iloc[0]
    st.subheader("Training event map", anchor="training-event-map")
    st.caption(f"{len(visible)} of {roster_size} event groups · {visible.rows.sum():,} training rows")
    st.caption("Click a pin for details. Pins mark the median sample coordinates.")
    st.caption(":orange[●] Added this stage · :gray[●] Earlier stages · :violet[●] Focused event")
    render_event_map(visible, overview, stage, selected)

    st.subheader("Event table")
    if selected is not None:
        st.markdown(f"**{selected.study_area}** · {selected.label_window}  \n"
                    f"{selected.flood:,} flood samples · {selected.non_flood:,} dry samples · "
                    "[View focused pin](#training-event-map)")
        st.caption(f"Sample center {selected.latitude:.4f}° N, {selected.longitude:.4f}° E · {selected.label_source}")
    else:
        st.caption("Select a table cell to focus its event on the map.")
    display = visible[["study_area", "label_window", "label_source", "stage_rows", "rows", "flood", "non_flood"]]
    key = f"training_table_{st.session_state.get('training_table_revision', 0)}"
    st.dataframe(
        display.rename(columns={
            "study_area": "Study area", "label_window": "Label date or window", "label_source": "Label source",
            "stage_rows": "Stage total", "rows": "Training rows", "flood": "Flood rows", "non_flood": "Dry rows",
        }),
        width="stretch", height=410, hide_index=True, key=key,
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
    stages = sorted(int(size) for size in roster.stage_rows.unique())
    state = st.session_state
    playing = state.get("training_replay_start") is not None
    if playing:
        state.training_stage = stages[min(expansion_step(), len(stages) - 1)]
    elif "training_stage" not in state:
        state.training_stage = stages[-1]
    stage = st.sidebar.select_slider(
        "Training stage", options=stages, format_func=lambda size: f"{size:,}", key="training_stage",
        help="Cumulative training rows at each of the seven expansion stages.", on_change=show_overview,
    )

    place_col, source_col, view_col = st.columns([1.1, 1, 1.2])
    query = place_col.text_input("Find a place or year", placeholder="e.g. Assam 2020", key="training_query")
    source_groups = roster.label_source.str.split(" (DFO ", n=1, regex=False).str[0]
    source = source_col.selectbox("Label source", ["All sources", *sorted(source_groups.unique())], key="training_source")
    scope = view_col.radio("Show events", ("Through stage", "Added at stage"), horizontal=True, key="training_stage_view")
    with st.container(horizontal=True):
        st.button("Pause expansion" if playing else "Play expansion", key="training_play", on_click=toggle_expansion,
                  args=(stages,))
        st.button("Map overview", key="training_overview", on_click=show_overview)

    stage_label = st.fragment(render_stage_label, run_every=FRAME_SECONDS) if playing else render_stage_label
    stage_label(stages, stage, playing)
    added = roster.loc[roster.stage_rows.eq(stage)]
    cards = st.columns(4)
    cards[0].metric("Event groups added", f"{len(added):,}", border=True)
    cards[1].metric("Training rows added", f"{added.rows.sum():,}", border=True)
    cards[2].metric("Flood rows added", f"{added.flood.sum():,}", border=True)
    cards[3].metric("Dry rows added", f"{added.non_flood.sum():,}", border=True)
    st.caption("Stage totals cover all events added at that stage. The filters apply to the map and table.")

    matches = roster.stage_rows.notna()
    if source != "All sources":
        matches &= source_groups.eq(source)
    search_text = (roster.study_area + " " + roster.label_window).str.casefold()
    for term in query.casefold().split():
        matches &= search_text.str.contains(term, regex=False)
    overview = roster.loc[matches]
    at_stage = overview.stage_rows.eq(stage) if scope == "Added at stage" else overview.stage_rows.le(stage)
    render_explorer(overview.loc[at_stage], overview, len(roster), stage)
