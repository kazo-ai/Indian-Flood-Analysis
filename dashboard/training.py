"""Explore the 150,000 Indian training rows used by Models A and E."""

import streamlit as st

from dashboard.data_sources import DATA, FIGURES, read_csv


ROSTER = DATA / "india_training_events.csv"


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

    with st.expander("Full training coverage map and sample growth"):
        st.image(FIGURES / "ae_india_training_coverage.png")
