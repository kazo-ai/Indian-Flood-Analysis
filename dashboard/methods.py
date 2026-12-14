"""Interactive evidence for model, predictor, and cutoff selection."""

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import (
    DATA, FIGURES, H2, M21, MODEL_COLORS, MODEL_MANIFEST, OUTPUTS, REPOSITORY, TRANSFER,
    read_csv,
)

LEADERBOARDS = {
    "Original · Held-out events": "combined_event_leaderboard.csv",
    "Original · Spatial blocks": "combined_block_leaderboard.csv",
    "15 predictors · Held-out events": None,
}
RERUN = "15 predictors · Held-out events"
MODEL_METRICS = {"ROC-AUC": "auc", "Flood F1": "f1", "Accuracy": "accuracy"}
RERUN_FOLDS = TRANSFER / "work/all_model_india/results/all_26_fold_scores.csv"
SEPARATE_ORIGINAL_FOLDS = {"H4 CNN-BiLSTM": "H4_CNN-BiLSTM", "M24 TabNet": "M24_TabNet"}
PREDICTOR_STAGES = (
    "Screen 2–15 families", "Test river predictors at 150k", "Compare A, D, E, and F at 150k",
)
STAGE_NOTES = {
    PREDICTOR_STAGES[0]: (
        "Four original Indian events and 32,000 rows. The screening tried minimum leaf sizes "
        "of 1 and 10. The 15-family set had the highest mean flood F1 on the held-out events."
    ),
    PREDICTOR_STAGES[1]: (
        "Same 150,000 training rows and the same regional holdouts for every candidate. Adding "
        "nearby low ground and upstream drainage area to all 15 inputs gave the highest India "
        "ROC-AUC in this trial. That 17-family fit became Model A."
    ),
    PREDICTOR_STAGES[2]: (
        "E adds five hydrology and soil inputs and removes rainfall, aspect, and curvature "
        "from A. F adds a rainfall-extreme predictor to E and narrowly led this India ROC-AUC "
        "comparison. The four-site comparison retains A, which had the highest mean accuracy "
        "of the two released models, and E, which scored highest in Laos among that pair."
    ),
}
PREDICTORS = {
    "elevation": ("Elevation", "Height above sea level from the elevation model."),
    "slope": ("Slope", "Steepness of the terrain at a location."),
    "aspect_east": ("Slope aspect", "East and north components encode the direction a slope faces."),
    "curvature": ("Curvature", "Local terrain bending derived from the elevation grid."),
    "twi": ("Topographic wetness index", "Combines upstream contributing area and slope."),
    "spi": ("Stream power index", "Combines contributing area with terrain grade."),
    "distance_to_river": ("Distance to a modeled channel", "Distance to a channel defined from the drainage grid."),
    "ndvi": ("Vegetation index (NDVI)", "Historical vegetation greenness from satellite observations."),
    "land_cover": ("Land cover", "Surface class such as cropland, built-up area, forest, or water."),
    "rainfall": ("Annual rainfall", "Long-term precipitation climatology."),
    "soil_texture": ("Soil texture", "Mapped surface soil texture class."),
    "hand": ("Height above drainage", "Local height relative to the nearest modeled drainage."),
    "relative_elevation_300m": ("300 m relative elevation", "Elevation minus the local mean within 300 m."),
    "relief_300m": ("300 m relief", "Difference between the highest and lowest nearby elevations."),
    "channel_fraction_1km": ("Channel fraction within 1 km", "Share of nearby grid cells meeting the channel definition."),
    "low_hand_fraction_1km": ("Low ground within 1 km", "Share of nearby valid terrain within 5 m of drainage."),
    "max_log_upstream_area_1km": ("Maximum upstream area within 1 km", "Log-transformed largest contributing area nearby."),
    "stream_order": ("Stream order", "Size class of the nearest HydroRIVERS reach."),
    "curve_number": ("Runoff curve number", "Indicator of rainfall runoff based on soils and land cover."),
    "permanent_water_distance_m": ("Distance to persistent water", "Distance to mapped persistent surface water."),
    "drainage_density_2km": ("Drainage density within 2 km", "Channel length per unit area in the surrounding terrain."),
    "saturated_conductivity_topsoil_cm_day": ("Topsoil hydraulic conductivity", "Rate at which water moves through saturated topsoil."),
}


def completed_event_folds(path):
    frame = read_csv(path)
    return frame.loc[frame.cv.eq("event") & frame.status.eq("ok")]


def held_out_event_scores(protocol, threshold_policy="inner_tuned"):
    if protocol == RERUN:
        table = read_csv(RERUN_FOLDS)
        scores = table.loc[table.threshold_policy.eq(threshold_policy)].rename(columns={"roc_auc": "auc"})
    else:
        main = completed_event_folds(OUTPUTS / "final_evaluation/results_per_fold.csv")
        events_by_fold = main[["fold", "test_events"]].drop_duplicates()
        frames = [main]
        for folder in SEPARATE_ORIGINAL_FOLDS.values():
            extra = completed_event_folds(OUTPUTS / "difficult_models" / folder / "results_per_fold.csv")
            # These archives used the same LeaveOneGroupOut split and saved only the fold ID.
            frames.append(extra.merge(events_by_fold, on="fold", how="left", validate="many_to_one"))
        scores = pd.concat(frames, ignore_index=True).rename(columns={
            "test_events": "event", "AUC": "auc", "F1": "f1", "Accuracy": "accuracy",
        })
    return scores[["model", "event", *MODEL_METRICS.values()]]


def leaderboard(protocol, threshold_policy="inner_tuned"):
    if protocol == RERUN:
        scores = held_out_event_scores(protocol, threshold_policy)
        return scores.groupby("model", as_index=False)[list(MODEL_METRICS.values())].mean()
    frame = read_csv(OUTPUTS / "final_evaluation" / LEADERBOARDS[protocol])
    return frame[["model", "AUC_mean", "F1_mean", "Accuracy_mean"]].rename(
        columns={"AUC_mean": "auc", "F1_mean": "f1", "Accuracy_mean": "accuracy"}
    )


def render_model_pair(protocol, policy, metric_name, extra, h2):
    st.subheader("Compare two models by event")
    if protocol == RERUN:
        cutoff = "India-tuned cutoffs" if policy == "inner_tuned" else "Common cutoff 0.50"
        st.caption(f"15-predictor held-out events · {cutoff}")
        key = "rerun"
    else:
        st.caption("Original held-out events · 21 predictors")
        key = "original"
    scores = held_out_event_scores(protocol, policy)
    names = sorted(scores.model.unique())
    left, right = st.columns(2)
    first = left.selectbox("First model", names, index=names.index(extra), key=f"event_pair_first_{key}")
    remaining = [name for name in names if name != first]
    second = right.selectbox("Second model", remaining, index=remaining.index(extra if first == h2 else h2),
                            key=f"event_pair_second_{key}")

    metric = MODEL_METRICS[metric_name]
    pair = scores.loc[scores.model.isin((first, second))].pivot(index="event", columns="model", values=metric)
    labels = pair.index.str.replace("_", " ", regex=False).str.title().tolist()
    figure = go.Figure([
        go.Bar(
            x=pair[model].tolist(), y=labels, name=model, text=pair[model].map("{:.4f}".format).tolist(),
            marker_color=MODEL_COLORS[color], orientation="h", textposition="outside",
            hovertemplate=f"%{{y}}<br>{metric_name} %{{x:.4f}}<extra>%{{fullData.name}}</extra>",
        )
        for model, color in ((first, "A"), (second, "E"))
    ])
    figure.update_layout(
        height=350, barmode="group", margin=dict(l=10, r=25, t=50, b=44),
        xaxis_title=metric_name, xaxis_range=[0, 1.12], yaxis_autorange="reversed",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="held_out_event_pair")
    if protocol != RERUN and SEPARATE_ORIGINAL_FOLDS.keys() & {first, second}:
        st.caption("The original H4 CNN-BiLSTM and M24 TabNet scores use provisional fast configurations.")


def render_models():
    st.title("Why Extra Trees?")
    st.write(
        "Extra Trees led the original held-out-event comparison by ROC-AUC. "
        "That test was the closest of the original two designs to moving into a new flood event. "
        "H2 soft voting led the original spatial-block comparison and the later common-input rerun."
    )
    protocol_col, metric_col = st.columns([1.5, 1])
    with protocol_col:
        protocol = st.selectbox("Evaluation run", list(LEADERBOARDS), key="model_protocol")
    with metric_col:
        metric_name = st.selectbox("Rank models by", list(MODEL_METRICS), key="ranking_metric")
    policy = "inner_tuned"
    if protocol == RERUN:
        cutoff_label = st.radio("Rerun cutoff policy", ("India-tuned cutoff", "Common cutoff 0.50"), horizontal=True)
        if cutoff_label == "Common cutoff 0.50":
            policy = "fixed_0.50"
    metric = MODEL_METRICS[metric_name]
    table = leaderboard(protocol, policy).sort_values([metric, "model"], ascending=[False, True]).reset_index(drop=True)
    table.insert(0, "Rank", table[metric].rank(method="min", ascending=False).astype(int))
    extra = table[table.model.isin([M21, "Extra Trees"])].iloc[0]
    h2 = table[table.model.isin([H2, "H2 soft voting"])].iloc[0]
    columns = st.columns(3)
    columns[0].metric("Models evaluated", len(table), border=True)
    columns[1].metric("Extra Trees rank", f"#{extra['Rank']}", f"{extra[metric]:.4f} {metric_name}",
                      delta_color="off", border=True)
    columns[2].metric("H2 soft-voting rank", f"#{h2['Rank']}", f"{h2[metric]:.4f} {metric_name}",
                      delta_color="off", border=True)
    limit = st.slider("Models shown in chart", min_value=5, max_value=len(table), value=12, key="ranking_limit")
    visible = table.head(limit).iloc[::-1]
    colors = [MODEL_COLORS["A"] if name in (M21, "Extra Trees") else MODEL_COLORS["E"]
              if name in (H2, "H2 soft voting") else "#8FA5B5" for name in visible.model]
    figure = go.Figure(go.Bar(
        x=visible[metric], y=visible.model, text=visible[metric].map("{:.4f}".format),
        marker_color=colors, orientation="h", textposition="outside",
        hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
    ))
    figure.update_layout(height=max(330, 29 * limit + 100), margin=dict(l=10, r=30, t=15, b=35),
                         xaxis_title=metric_name, xaxis_range=[0, 1.08], yaxis_title=None)
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="model_ranking")
    if protocol == RERUN:
        st.caption(
            "All 26 models used the same 15 predictor families and the original 32,000 rows across four India event holdouts. "
            "The table averages the four event scores equally. "
            "The cutoff policy changes binary calls and leaves the ROC-AUC ranking fixed."
        )
    elif protocol == "Original · Spatial blocks":
        st.caption("Nearby samples were grouped into spatial blocks. The test asked how models transfer to withheld blocks.")
    else:
        st.caption("Each fold withheld an entire historical flood event. This is the original 21-predictor evaluation.")
    render_model_pair(protocol, policy, metric_name, extra.model, h2.model)
    with st.expander("All ranked scores"):
        display = table.rename(columns={"model": "Model", "auc": "ROC-AUC", "f1": "Flood F1", "accuracy": "Accuracy"})
        st.dataframe(display, width="stretch", hide_index=True)
    with st.expander("Original model comparison figures"):
        st.image(FIGURES / "02_spatial_vs_event_auc.png", width="stretch")
        st.image(FIGURES / "06_event_auc_heatmap.png", width="stretch")
    st.markdown(f"[Read the benchmark protocols]({REPOSITORY}#from-four-indian-floods-to-the-150k-transfer-models)")


def predictor_results(stage):
    if stage == PREDICTOR_STAGES[0]:
        source = TRANSFER / "work" / "locked_transfer" / "results" / "india_candidate_scores.csv"
        frame = read_csv(source).sort_values("f1", ascending=False).drop_duplicates("size").sort_values("size")
        return pd.DataFrame({
            "Variant": frame["size"].map(lambda n: f"{n} families"),
            "Families": frame["size"], "ROC-AUC": frame.roc_auc,
            "Flood F1": frame.f1, "Cutoff": frame.cutoff,
        })
    river = stage == PREDICTOR_STAGES[1]
    trial = "river_predictor_trial" if river else "india_def_150k"
    lock = json.loads((TRANSFER / "work" / trial / "results" / "india_model_lock.json").read_text())
    names = ({"baseline": "15-family baseline", "add": "A · Add both", "replace": "Swap two"}
             if river else {"baseline": "A · Base", "D": "D · Add five", "E": "E · Remove three", "F": "F · Add rainfall extreme"})
    return pd.DataFrame([
        {"Variant": names[key], "Families": len(model["columns"]) - int("aspect_east" in model["columns"]),
         "ROC-AUC": model["mean_india_auc"], "Flood F1": model["mean_india_f1"], "Cutoff": model["cutoff"]}
        for key, model in lock["models"].items()
    ])


def render_predictor_comparison():
    st.subheader("How the predictor sets changed")
    left, right = st.columns([1.5, 1])
    with left:
        stage = st.selectbox("Predictor experiment", PREDICTOR_STAGES, key="predictor_stage")
    with right:
        metric = st.radio("Compare India holdout scores", ("ROC-AUC", "Flood F1"), horizontal=True)
    st.write(STAGE_NOTES[stage])
    variants = predictor_results(stage)
    figure = px.bar(variants, x="Variant", y=metric, text_auto=".4f", hover_data=["Families", "Cutoff"])
    figure.update_traces(marker_color=MODEL_COLORS["E"], textposition="outside")
    figure.update_layout(height=320, margin=dict(l=0, t=10, r=10, b=38), xaxis_title=None,
                         yaxis_range=[0, 1.0], yaxis_title=f"Mean {metric}")
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="predictor_comparison")
    st.dataframe(
        variants, width="stretch", hide_index=True,
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Flood F1": st.column_config.NumberColumn(format="%.4f"),
            "Cutoff": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def render_inputs():
    with st.expander("Explore the exact A and E inputs", expanded=True):
        a = set(MODEL_MANIFEST["models"]["A"]["columns"])
        e = set(MODEL_MANIFEST["models"]["E"]["columns"])
        groups = {
            "All families": a | e, "Shared": a & e,
            "A only": a - e, "E only": e - a,
        }
        group = st.radio("Predictor membership", list(groups), horizontal=True, key="predictor_membership")
        input_ids = [key for key in PREDICTORS if key in groups[group]]
        rows = [
            {"Predictor family": PREDICTORS[key][0],
             "Model A": "Yes" if key in a else "—",
             "Model E": "Yes" if key in e else "—",
             "What it measures": PREDICTORS[key][1]}
            for key in input_ids
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Aspect is one predictor family encoded as separate east and north components in Model A.")


def cutoff_curve(model, region):
    data = read_csv(DATA / "india_cutoff_counts.csv")
    data = data[data.model.eq(model)].copy()
    if region != "All holdout regions":
        data = data[data.region.eq(region)]
    data["Flood F1"] = 2 * data.caught_flood / (data.actual_flood + data.caught_flood + data.false_alarms)
    data["Flood recall"] = data.caught_flood / data.actual_flood
    data["False alarm rate"] = data.false_alarms / data.actual_dry
    return data.groupby("cutoff_percent").agg({
        "Flood F1": "mean", "Flood recall": "mean", "False alarm rate": "mean",
        "caught_flood": "sum", "false_alarms": "sum", "actual_flood": "sum", "actual_dry": "sum",
    })


def confusion_counts(row):
    return (
        int(row.caught_flood), int(row.actual_flood - row.caught_flood),
        int(row.false_alarms), int(row.actual_dry - row.false_alarms),
    )


def render_confusion_matrix(label, cutoff, row, reference=None):
    counts = confusion_counts(row)
    names = ("Floods caught", "Missed floods", "False alarms", "Correctly dry")
    cells = []
    for count, locked, name in zip(counts, reference or counts, names, strict=True):
        change = f" ({count - locked:+,})" if count != locked else ""
        cells.append(f"<b>{count:,}</b>{change}<br>{name}")

    figure = go.Figure(go.Heatmap(
        x=["Called flood", "Called dry"], y=["Reference flood", "Reference dry"],
        z=[[0, 1], [1, 0]], text=[cells[:2], cells[2:]], texttemplate="%{text}",
        textfont={"color": "#253943", "size": 12}, colorscale=[(0, "#DDEFE9"), (1, "#F9E7DD")],
        showscale=False, hoverinfo="skip", xgap=3, ygap=3,
    ))
    figure.update_layout(height=185, margin=dict(l=106, r=4, t=30, b=4),
                         xaxis_side="top", yaxis_autorange="reversed")
    st.markdown(f"**{label} cutoff {cutoff:.2f}** · Flood F1 {row['Flood F1']:.3f}")
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "staticPlot": True},
                    key=f"{label.lower()}_cutoff_matrix")


def render_cutoffs():
    st.subheader("Try a cutoff on the India holdouts")
    st.write(
        "The cutoff turns a susceptibility score into a flood call. "
        "A site is flagged when its score is strictly above the cutoff. "
        "The released models use the cutoff with the highest mean flood F1 across Assam, Bihar, and Kerala."
    )
    left, right = st.columns(2)
    with left:
        model = st.radio("Model for cutoff experiment", ("A", "E"), horizontal=True, key="cutoff_model")
    with right:
        region = st.selectbox("India holdout", ("All holdout regions", "Assam", "Bihar", "Kerala"), key="cutoff_region")
    locked = round(100 * MODEL_MANIFEST["models"][model]["cutoff"])
    cutoff = st.slider(
        "Trial cutoff", min_value=0.05, max_value=0.95, value=locked / 100,
        step=0.01, key=f"trial_cutoff_{model}", format="%.2f",
    )
    trial = round(cutoff * 100)
    curve = cutoff_curve(model, region)
    row = curve.loc[trial]
    locked_row = curve.loc[locked]
    st.markdown("#### Confusion matrices")
    st.caption("Changes in parentheses compare the trial with the locked cutoff.")
    baseline_col, trial_col = st.columns(2)
    with baseline_col:
        render_confusion_matrix("Locked", locked / 100, locked_row)
    with trial_col:
        render_confusion_matrix("Trial", cutoff, row, reference=confusion_counts(locked_row))

    figure = go.Figure()
    for name, color in (("Flood F1", MODEL_COLORS["E"]), ("Flood recall", "#456BA6"),
                        ("False alarm rate", MODEL_COLORS["A"])):
        figure.add_trace(go.Scatter(
            x=curve.index / 100, y=curve[name], mode="lines", name=name, line={"color": color, "width": 2},
            hovertemplate="Cutoff %{x:.2f}<br>%{y:.1%}<extra>%{fullData.name}</extra>",
        ))
    figure.add_vline(x=locked / 100, line_dash="dash", line_color="#43566A")
    if trial != locked:
        figure.add_vline(x=cutoff, line_dash="dot", line_color="#78549B")
    figure.add_trace(go.Scatter(x=[cutoff], y=[row["Flood F1"]], mode="markers", name="Trial F1",
                                marker={"color": "#78549B", "size": 10}))
    figure.update_layout(height=390, margin=dict(l=0, r=15, t=15, b=48), legend={"orientation": "h", "y": 1.1},
                         xaxis_title="Score cutoff", yaxis_title="Holdout metric",
                         yaxis={"tickformat": ".0%", "range": [0, 1.02]})
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="cutoff_chart")
    st.caption(
        f"Model {model}'s locked cutoff is {locked / 100:.2f} (dashed line). "
        "The slider changes the India holdout view. The external scores and downloads use the locked values."
    )
    if region == "All holdout regions":
        st.caption("Flood F1 and curve metrics average regions equally. The matrices add up counts across the three regions.")


def render_predictors():
    st.title("Predictors and cutoffs")
    st.write("Follow the India holdout experiments behind the two released models.")
    render_predictor_comparison()
    render_inputs()
    st.divider()
    render_cutoffs()
