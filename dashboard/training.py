"""Explore the released models' training roster and 150k H2 benchmark."""

import streamlit as st

from dashboard.data_sources import DATA, FIGURES, SITES, TRANSFER, read_csv


ROSTER = DATA / "india_training_events.csv"
H2_SCORES = TRANSFER / "outputs/h2_150k/external_scores.csv"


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
    stage = st.selectbox("Expansion stage", list(stage_options), format_func=stage_options.get, key="training_stage")
    visible = roster.loc[roster.stage_rows.eq(stage)] if stage else roster
    st.caption(f"Showing {len(visible)} event groups with {visible.rows.sum():,} training rows.")
    st.dataframe(
        visible.rename(columns={
            "study_area": "Study area", "label_window": "Label date or window", "label_source": "Label source",
            "stage_rows": "Stage total", "rows": "Training rows", "flood": "Flood rows", "non_flood": "Dry rows",
        }),
        column_order=("Study area", "Label date or window", "Label source", "Stage total",
                      "Training rows", "Flood rows", "Dry rows"),
        hide_index=True,
    )
    st.download_button("Download all 45 event groups (CSV)", ROSTER.read_bytes(), ROSTER.name, "text/csv")
    with st.expander("Training coverage map and sample growth"):
        st.image(FIGURES / "ae_india_training_coverage.png")

    st.subheader("Extra Trees vs H2 soft voting")
    st.caption(
        "Both algorithms used the same 150,000 Indian rows and the same A and E inputs. Cutoffs were "
        "selected on India holdouts. The four external samples were reused across experiments."
    )
    scores = read_csv(H2_SCORES)
    site = st.selectbox("External test site", list(SITES), format_func=SITES.get, key="h2_test_site")
    results = scores.loc[scores.site.eq(site)].assign(
        accuracy=lambda frame: frame.accuracy * 100,
        floods_caught=lambda frame: frame.caught_flood.astype(int).astype(str) + " / " + frame.actual_flood.astype(int).astype(str),
        dry_false_alarms=lambda frame: frame.false_alarms.astype(int).astype(str) + " / " + frame.actual_dry.astype(int).astype(str),
    )
    st.dataframe(
        results.rename(columns={
            "model": "Algorithm", "predictor_set": "Inputs", "cutoff": "Cutoff", "accuracy": "Accuracy",
            "roc_auc": "ROC-AUC", "f1": "Flood F1", "floods_caught": "Floods caught", "dry_false_alarms": "False alarms",
        }),
        column_order=("Inputs", "Algorithm", "Cutoff", "Accuracy", "ROC-AUC", "Flood F1", "Floods caught", "False alarms"),
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.2f%%"),
            "Cutoff": st.column_config.NumberColumn(format="%.2f"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
            "Flood F1": st.column_config.NumberColumn(format="%.3f"),
        },
        hide_index=True,
    )
    st.download_button("Download all comparison metrics (CSV)", H2_SCORES.read_bytes(), H2_SCORES.name, "text/csv")
