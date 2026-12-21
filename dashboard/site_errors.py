"""Inspect labeled test locations misclassified by the selected pair."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import DATA, MODEL_LABELS, SCORECARD_COLORS, TEST_CUTOFF_TRADEOFF_CURVES, read_csv

ERROR_TYPES = (
    (True, "Missed floods", "#B74823", "#FF9D72"),
    (False, "False alarms", "#12578D", "#7EC3F1"),
)
CUTOFF_CHANGES = (
    (True, True, "Floods recovered", "#107A65", "#64D8B2"),
    (True, False, "Newly missed floods", "#B74823", "#FF9D72"),
    (False, True, "False alarms added", "#853E96", "#DDB5F0"),
    (False, False, "False alarms removed", "#12578D", "#7EC3F1"),
)
ALL_TEST_CHANGES = "All changes"
TEST_CHANGE_TYPES = (ALL_TEST_CHANGES, *(label for _, _, label, _, _ in CUTOFF_CHANGES))
ACCURACY_CHANGE = "Accuracy change (pp)"
FLOOD_F1_CHANGE = "Flood F1 change"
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


@st.cache_data(show_spinner=False)
def load_test_cutoff_changes(site, model):
    with np.load(DATA / f"test_errors_{site}.npz", allow_pickle=False) as archive:
        locked, best = archive[model], archive[f"{model}_test_best"]
        changed = locked != best
        return {"locked": locked[changed], "test_best": best[changed],
                **{key: archive[key][changed] for key in ("lon", "lat", "flood")}}


def point_map_layout(lon, lat, dark):
    center = {"lon": (lon.min() + lon.max()) / 2, "lat": (lat.min() + lat.max()) / 2}
    cosine = np.cos(np.deg2rad(center["lat"]))
    span = max(np.ptp(lon) * cosine, np.ptp(lat), 0.01)
    return {"style": "carto-darkmatter" if dark else "carto-positron",
            "center": center, "zoom": np.log2(205 * cosine / span)}


def select_test_point(site, data, groups, visible, key):
    lon, lat = data["lon"], data["lat"]
    dark = st.context.theme.type == "dark"
    figure = go.Figure()
    for label, light_color, dark_color, mask in groups:
        if mask.any():
            figure.add_trace(go.Scattermap(
                lon=lon[mask], lat=lat[mask], customdata=np.flatnonzero(mask),
                mode="markers", name=label,
                marker={"color": dark_color if dark else light_color, "size": 4 if len(lon) > 10000 else 9},
                selected={"marker": {"opacity": 1, "size": 13}},
                unselected={"marker": {"opacity": 0.8}},
                hovertemplate=f"{label}<br>%{{lat:.5f}}°, %{{lon:.5f}}°<extra></extra>",
            ))
    figure.update_layout(
        map=point_map_layout(lon, lat, dark),
        height=460, margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"orientation": "h", "x": 0.02, "y": 0.99, "itemclick": False, "itemdoubleclick": False},
        showlegend=True, uirevision=site, clickmode="event+select",
    )
    selection = st.plotly_chart(
        figure, width="stretch", key=key, on_select="rerun",
        selection_mode="points", config={"displaylogo": False},
    )
    points = selection["selection"]["points"]
    if points:
        index = int(points[-1]["customdata"])
        if 0 <= index < len(visible) and visible[index]:
            return index
    return None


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

    groups = [(label, light, dark, model_errors & (flood == actual))
              for (actual, label, light, dark), enabled in zip(ERROR_TYPES, (show_misses, show_alarms)) if enabled]
    visible = np.logical_or.reduce([mask for _, _, _, mask in groups])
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
    policy_suffix = "_best" if cutoff_mode == "test_best" else ""
    key = f"error_points_{site}{pair_suffix}{policy_suffix}"
    index = select_test_point(site, data, groups, visible, key)
    if index is None:
        detail.markdown("Click a marker to see the reference label and both predictions.")
    else:
        predictions = " · ".join(f"**{MODEL_LABELS[model]}** {LABELS[data[model][index]]}" for model in models)
        detail.markdown(f"**Reference label** {LABELS[flood[index]]} · {predictions} · {lat[index]:.5f}°, {lon[index]:.5f}°")


def cutoff_change_masks(data):
    flood, best = data["flood"], data["test_best"]
    return {label: (flood == actual) & (best == call) for actual, call, label, _, _ in CUTOFF_CHANGES}


def cutoff_change_counts(masks):
    return {label: int(mask.sum()) for label, mask in masks.items()}


def cutoff_metric_changes(record):
    return 100 * (record.accuracy - record.locked_accuracy), record.f1 - record.locked_f1


@st.cache_data(show_spinner=False)
def all_site_cutoff_changes_csv(sites, cutoffs):
    rows = []
    for site, area in sites.items():
        for model, label in MODEL_LABELS.items():
            record = cutoffs.loc[(site, model)]
            masks = cutoff_change_masks(load_test_cutoff_changes(site, model))
            accuracy_change, f1_change = cutoff_metric_changes(record)
            rows.append({
                "Study area": area,
                "Model": label,
                "Labeled test points": int(record.n),
                "India-locked cutoff": record.locked_cutoff,
                "Best cutoff on test sample": record.cutoff,
                "India-locked accuracy (%)": 100 * record.locked_accuracy,
                "Accuracy at best test cutoff (%)": 100 * record.accuracy,
                ACCURACY_CHANGE: accuracy_change,
                "India-locked flood F1": record.locked_f1,
                "Flood F1 at best test cutoff": record.f1,
                FLOOD_F1_CHANGE: f1_change,
                **cutoff_change_counts(masks),
            })
    return pd.DataFrame(rows).to_csv(index=False)


def test_cutoff_limit_results(sites, cutoffs, sweep, limit):
    results = []
    for site, area in sites.items():
        for model, label in MODEL_LABELS.items():
            record = cutoffs.loc[(site, model)]
            points = sweep.loc[(site, model)]
            eligible = points.loc[100 * points.false_alarms <= limit * record.actual_dry]
            # Use the highest cutoff when recall ties.
            cutoff = eligible.index[eligible.caught_flood.eq(eligible.caught_flood.max())].max()
            selected = points.loc[cutoff]
            results.append({"Study area": area, "Model": label, "Cutoff": selected.name,
                            "Flood recall": selected.caught_flood / record.actual_flood,
                            "False-alarm rate": selected.false_alarms / record.actual_dry})
    return pd.DataFrame(results)


def render_test_cutoff_tradeoff(site, sites, cutoffs):
    with st.expander("Flood recall vs. false-alarm rate"):
        limit = st.slider("Max false-alarm rate", min_value=0, max_value=100, value=10,
                          format="%d%%", key="max_test_false_alarm_rate")
        sweep = read_csv(TEST_CUTOFF_TRADEOFF_CURVES).set_index(["site", "model", "cutoff"]).sort_index()
        all_results = test_cutoff_limit_results(sites, cutoffs, sweep, limit)
        recommendations = all_results.loc[all_results["Study area"].eq(sites[site])]
        recommendations = recommendations.drop(columns="Study area").set_index("Model")
        site_sweep = sweep.loc[site]
        site_cutoffs = cutoffs.loc[site]
        figure = go.Figure()
        hover = ("Cutoff %{customdata:.5g}<br>Flood recall %{y:.2%}"
                 "<br>False-alarm rate %{x:.2%}<extra>%{fullData.name}</extra>")
        for model, label in MODEL_LABELS.items():
            record = site_cutoffs.loc[model]
            points = site_sweep.loc[model].sort_index(ascending=False)
            rates = pd.DataFrame({"recall": points.caught_flood / record.actual_flood,
                                  "false_alarm_rate": points.false_alarms / record.actual_dry})
            cutoff = recommendations.loc[label, "Cutoff"]
            color = SCORECARD_COLORS[model]
            figure.add_scatter(
                x=rates.false_alarm_rate.tolist(), y=rates.recall.tolist(), customdata=rates.index.tolist(),
                mode="lines", name=label, legendgroup=model, line={"color": color}, hovertemplate=hover,
            )
            marked = rates.loc[[record.locked_cutoff, record.cutoff, cutoff]]
            figure.add_scatter(
                x=marked.false_alarm_rate.tolist(), y=marked.recall.tolist(), customdata=marked.index.tolist(),
                mode="markers", name=label, legendgroup=model, showlegend=False,
                marker={"symbol": ["circle-open", "diamond", "square-open"], "color": color,
                        "size": [14, 8, 18], "line": {"width": 2}},
                text=["India-locked", "Best on test sample", "Highest recall within limit"],
                hovertemplate="%{text}<br>" + hover,
            )
        st.dataframe(recommendations.reset_index(), hide_index=True, width="stretch", key="test_cutoff_limit_results",
                     column_config={"Cutoff": st.column_config.NumberColumn(format="%.5f"),
                                    "Flood recall": st.column_config.NumberColumn(format="percent"),
                                    "False-alarm rate": st.column_config.NumberColumn(format="percent")})
        export = all_results[["Study area", "Model", "Cutoff"]].assign(**{
            "Highest flood recall (%)": 100 * all_results["Flood recall"],
            "Actual false-alarm rate (%)": 100 * all_results["False-alarm rate"],
        })
        export.insert(2, "Max false-alarm rate (%)", limit)
        st.download_button("Download all-site limit CSV", data=export.to_csv(index=False),
                           file_name=f"false_alarm_limit_{limit}pct_all_sites.csv", mime="text/csv", on_click="ignore")
        figure.add_vline(x=limit / 100, line_dash="dot", line_color="#7A8491")
        figure.update_xaxes(title_text="False-alarm rate", tickformat=".0%", range=[-0.015, 1.015])
        figure.update_yaxes(title_text="Flood recall", tickformat=".0%", range=[-0.015, 1.015])
        figure.update_layout(height=345, margin={"l": 52, "r": 22, "t": 12, "b": 64},
                             legend={"orientation": "h", "y": -0.24}, uirevision=site)
        st.caption("○ India-locked cutoff · ◆ Best test-sample accuracy cutoff · □ Highest recall within limit")
        st.plotly_chart(figure, width="stretch", key="test_cutoff_tradeoff", config={"displaylogo": False})


def render_test_cutoff_changes(site, model, sites, cutoffs):
    data_by_model = {name: load_test_cutoff_changes(site, name) for name in MODEL_LABELS}
    masks_by_model = {name: cutoff_change_masks(points) for name, points in data_by_model.items()}
    site_cutoffs = cutoffs.loc[site]
    results, tradeoffs = {}, []
    for name, label in MODEL_LABELS.items():
        accuracy_change, f1_change = cutoff_metric_changes(site_cutoffs.loc[name])
        results[label] = {**cutoff_change_counts(masks_by_model[name]),
                          ACCURACY_CHANGE: accuracy_change, FLOOD_F1_CHANGE: f1_change}
        if accuracy_change > 0 and f1_change < 0:
            tradeoffs.append(label)
    summary = pd.DataFrame(results).rename_axis("Change").reset_index()
    columns = list(results)
    formatted = (summary.style.format("{:,.0f}", subset=columns)
                 .format("{:+.2f}", subset=(summary["Change"].eq(ACCURACY_CHANGE), columns))
                 .format("{:+.4f}", subset=(summary["Change"].eq(FLOOD_F1_CHANGE), columns)))
    st.dataframe(formatted, hide_index=True, width="stretch", key="test_cutoff_change_counts")
    if tradeoffs:
        st.caption(f"Accuracy rose while flood F1 fell for **{', '.join(tradeoffs)}**.")
    st.caption("Changes are best test minus India-locked. The change filter applies to the map and point CSV.")
    st.download_button("Download all-site cutoff changes CSV", data=all_site_cutoff_changes_csv(sites, cutoffs),
                       file_name="all_site_test_cutoff_changes.csv", mime="text/csv", on_click="ignore")
    render_test_cutoff_tradeoff(site, sites, cutoffs)

    data = data_by_model[model]
    flood, best = data["flood"], data["test_best"]
    record = site_cutoffs.loc[model]
    st.caption(f"India-locked cutoff **{record.locked_cutoff:g}** → Best on test sample **{record.cutoff:g}** "
               f"· {int(record.n):,} labeled test points")
    controls, download = st.columns([2, 1], vertical_alignment="bottom")
    change_type = controls.selectbox("Change type", TEST_CHANGE_TYPES, key="test_cutoff_change_type")
    groups = [(label, light, dark, masks_by_model[model][label])
              for _, _, label, light, dark in CUTOFF_CHANGES if change_type in (ALL_TEST_CHANGES, label)]
    labels = [label for label, _, _, _ in groups]
    masks = [mask for _, _, _, mask in groups]
    visible = np.logical_or.reduce(masks)
    has_matches = visible.any()
    if has_matches:
        export = pd.DataFrame({
            "latitude": data["lat"][visible], "longitude": data["lon"][visible],
            "reference_label": np.where(flood[visible], LABELS[True], LABELS[False]),
            "india_locked_prediction": np.where(data["locked"][visible], LABELS[True], LABELS[False]),
            "best_test_prediction": np.where(best[visible], LABELS[True], LABELS[False]),
            "change_type": np.select(masks, labels, default="")[visible],
        })
        suffix = "" if change_type == ALL_TEST_CHANGES else "_" + change_type.lower().replace(" ", "_")
        with download:
            st.download_button("Download CSV", data=export.to_csv(index=False),
                               file_name=f"{site}_{model.lower()}_test_cutoff_changes{suffix}.csv",
                               mime="text/csv", on_click="ignore")

    if not has_matches:
        st.caption("No changed test points match this filter.")
        return

    detail = st.empty()
    index = select_test_point(site, data, groups, visible, f"test_cutoff_changes_{site}_{model}")
    if index is None:
        detail.caption("Click a marker to see the reference label and the prediction at each cutoff.")
    else:
        locked_label, best_label = LABELS[data["locked"][index]], LABELS[best[index]]
        detail.markdown(f"**Reference label** {LABELS[flood[index]]} · **India-locked** {locked_label} · "
                        f"**Best on test sample** {best_label} · {data['lat'][index]:.5f}°, {data['lon'][index]:.5f}°")
