"""Explore the 150,000 Indian training rows used by Models A and E."""

from math import log2

import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import DATA, read_csv


ROSTER = DATA / "india_training_events.csv"


def render_event_map(events):
    west, east = events.longitude.min(), events.longitude.max()
    south, north = events.latitude.min(), events.latitude.max()
    span = max(east - west, north - south, 0.5)
    figure = go.Figure(go.Scattermap(
        lon=events.longitude.tolist(),
        lat=events.latitude.tolist(),
        mode="markers",
        marker={"size": 13, "color": "#147078"},
        text=events.study_area.tolist(),
        customdata=events[["event", "label_window", "flood", "non_flood"]].values.tolist(),
        hovertemplate=(
            "<b>%{text}</b><br>%{customdata[1]}<br>"
            "Flood %{customdata[2]:,d} · Dry %{customdata[3]:,d}<extra></extra>"
        ),
    ))
    figure.update_layout(
        map={"style": "carto-positron", "center": {"lon": (west + east) / 2, "lat": (south + north) / 2},
             "zoom": min(8.5, log2(180 / span))},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=420,
        uirevision="|".join(events.event),
    )
    st.caption("Click a pin for details. Pins show each event group's median sample coordinates.")
    chart = st.plotly_chart(figure, key="training_map", on_select="rerun", selection_mode="points",
                            config={"displaylogo": False})
    points = chart["selection"]["points"]
    if points:
        event_id = points[-1]["customdata"][0]
        matched = events.loc[events.event.eq(event_id)]
        if not matched.empty:
            event = matched.iloc[0]
            st.markdown(f"**{event.study_area}** · {event.label_window}  \n"
                        f"{event.flood:,} flood samples · {event.non_flood:,} dry samples")
            st.caption(f"Sample center {event.latitude:.4f}° N, {event.longitude:.4f}° E · {event.label_source}")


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
    stage_options = {0: "All stages", 32_000: "Original 32,000 rows"}
    stage_options.update({size: f"Added at {size:,} cumulative rows"
                          for size in roster.stage_rows.unique() if size != 32_000})
    source_groups = roster.label_source.str.split(" (DFO ", n=1, regex=False).str[0]
    search_col, stage_col, source_col = st.columns([1.2, 1, 1])
    query = search_col.text_input("Find a place or year", placeholder="e.g. Assam 2020", key="training_query")
    stage = stage_col.selectbox(
        "Expansion stage", list(stage_options), format_func=stage_options.get, key="training_stage",
    )
    source = source_col.selectbox("Label source", ["All sources", *sorted(source_groups.unique())], key="training_source")

    matches = roster.stage_rows.eq(stage) if stage else roster.stage_rows.notna()
    if source != "All sources":
        matches &= source_groups.eq(source)
    search_text = (roster.study_area + " " + roster.label_window).str.casefold()
    for term in query.casefold().split():
        matches &= search_text.str.contains(term, regex=False)
    visible = roster.loc[matches]

    if visible.empty:
        st.info("No event groups match these filters.")
    else:
        st.caption(f"{len(visible)} of {len(roster)} event groups · {visible.rows.sum():,} training rows")
        render_event_map(visible)
        display = visible[["study_area", "label_window", "label_source", "stage_rows", "rows", "flood", "non_flood"]]
        st.dataframe(
            display.rename(columns={
                "study_area": "Study area", "label_window": "Label date or window", "label_source": "Label source",
                "stage_rows": "Stage total", "rows": "Training rows", "flood": "Flood rows", "non_flood": "Dry rows",
            }),
            hide_index=True,
        )
        st.download_button("Download shown events (CSV)", visible.to_csv(index=False), ROSTER.name, "text/csv",
                           on_click="ignore")
