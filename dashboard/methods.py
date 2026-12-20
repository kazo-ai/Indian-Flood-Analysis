"""Interactive evidence for model, predictor, and cutoff selection."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import (
    DATA, FIGURES, H2, M21, MODEL_COLORS, MODEL_MANIFEST, OUTPUTS, REPOSITORY, TRANSFER,
    read_csv,
)
from dashboard.model_index import MODELS
from dashboard.sites import STUDY_SITES, render_cutoff_curves

LEADERBOARDS = {
    "Original · Held-out events": "combined_event_leaderboard.csv",
    "Original · Spatial blocks": "combined_block_leaderboard.csv",
    "15 predictors · Held-out events": None,
}
RERUN = "15 predictors · Held-out events"
MODEL_METRICS = {"ROC-AUC": "auc", "Flood F1": "f1", "Accuracy": "accuracy"}
RERUN_FOLDS = TRANSFER / "work/all_model_india/results/all_26_fold_scores.csv"
SEPARATE_ORIGINAL_FOLDS = {"H4 CNN-BiLSTM": "H4_CNN-BiLSTM", "M24 TabNet": "M24_TabNet"}
EVENT_HOLDOUTS = "45 event groups"
ORIGINAL_HOLDOUTS = "Original cutoff selection"
ALL_EVENTS = "All event groups"
ALL_REGIONS = "All holdout regions"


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
        height=365, barmode="group", margin=dict(l=10, r=25, t=70, b=44),
        xaxis_title=metric_name, xaxis_range=[0, 1.12], yaxis_autorange="reversed",
        legend={"orientation": "h", "xref": "container", "x": 0, "xanchor": "left",
                "yref": "container", "y": 1, "yanchor": "top"},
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
    st.caption("The 26-model rerun used the 15-family inputs and original four events. "
               "Models A and E are Extra Trees refits on 150,000 rows with 17 and 19 families.")
    with st.expander("Model index · 26 configurations"):
        st.write(
            "The project uses M codes for model configurations and H labels for the original hybrid runs. "
            "M21 identifies Extra Trees. H2 (M07) identifies the soft-voting hybrid that averages scores "
            "from Random Forest, XGBoost, and a multilayer perceptron."
        )
        st.dataframe(
            pd.DataFrame(MODELS, columns=["ID", "Original ranking label", "Model", "What it does"]),
            width="stretch", hide_index=True,
            column_config={"ID": st.column_config.TextColumn(width="small")},
        )
        st.caption("H4 has its own ranking label. A and E are release labels for the two Extra Trees models.")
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


def cutoff_curve(model, region, protocol=ORIGINAL_HOLDOUTS):
    if protocol == EVENT_HOLDOUTS:
        data = read_csv(DATA / "india_event_cutoff_counts.csv").rename(columns={"event": "region"})
    else:
        data = read_csv(DATA / "india_cutoff_counts.csv")
    data = data[data.model.eq(model)].copy()
    if region not in (ALL_REGIONS, ALL_EVENTS):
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
    st.title("Cutoffs")
    st.write("A location is called flooded when its susceptibility score is above the cutoff.")
    protocol = st.radio("Validation run", (EVENT_HOLDOUTS, ORIGINAL_HOLDOUTS),
                        horizontal=True, key="cutoff_protocol")
    expanded = protocol == EVENT_HOLDOUTS
    if expanded:
        events = read_csv(DATA / "india_training_events.csv").set_index("event")
        event_names = (events.study_area + " · " + events.label_window.str[:4]).to_dict()
        st.caption("A and E were refitted for five folds, with every event group tested once. Both Assam years stayed together. "
                   "Training rows within 30 km of any test point were excluded from that fit.")
    else:
        st.caption("The released cutoffs maximized mean flood F1 on the original Assam, Bihar, and Kerala holdouts.")
    left, right = st.columns([1, 2])
    with left:
        model = st.radio("Model for cutoff experiment", ("A", "E"), horizontal=True, key="cutoff_model")
    with right:
        if expanded:
            region = st.selectbox("India holdout", [ALL_EVENTS, *event_names],
                                  format_func=lambda event: event_names.get(event, event), key="cutoff_event")
        else:
            region = st.selectbox("India holdout", (ALL_REGIONS, "Assam", "Bihar", "Kerala"), key="cutoff_region")
    locked = round(100 * MODEL_MANIFEST["models"][model]["cutoff"])
    cutoff = st.slider(
        "Trial cutoff", min_value=0.05, max_value=0.95, value=locked / 100,
        step=0.01, key=f"trial_cutoff_{model}", format="%.2f",
    )
    trial = round(cutoff * 100)
    curve = cutoff_curve(model, region, protocol)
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
    figure.update_layout(height=425, margin=dict(l=0, r=15, t=70, b=48),
                         legend={"orientation": "h", "xref": "container", "x": 0, "xanchor": "left",
                                 "yref": "container", "y": 1, "yanchor": "top"},
                         xaxis_title="Score cutoff", yaxis_title="Holdout metric",
                         yaxis={"tickformat": ".0%", "range": [0, 1.02]})
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="cutoff_chart")
    st.caption(
        f"Model {model}'s locked cutoff is {locked / 100:.2f} (dashed line). "
        "The slider changes the India holdout view. The external scores and downloads use the locked values."
    )
    if region in (ALL_EVENTS, ALL_REGIONS):
        units = "45 event groups" if expanded else "three regions"
        st.caption(f"Curve metrics weight the {units} equally. The matrices add up all sample counts.")
    if expanded:
        event_scores = read_csv(DATA / "india_event_auc.csv").query("model == @model").set_index("event")
        area_auc = event_scores.roc_auc.mean() if region == ALL_EVENTS else event_scores.loc[region, "roc_auc"]
        st.caption(f"ROC-AUC for this selection is {area_auc:.3f}. Moving the cutoff changes the flood calls.")
    render_cutoff_curves(STUDY_SITES, panel="cutoffs")
