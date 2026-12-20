"""Compare A/E importance and the archived predictor trials."""

import json
from textwrap import wrap

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_sources import BASELINE_LOCK, DATA, MODEL_COLORS, MODEL_LABELS, MODEL_MANIFEST, REPOSITORY, SITES, TRANSFER, read_csv
from dashboard.predictor_audit import A_INPUTS, E_INPUTS, RELEASED_INPUTS, STUDIES, STUDY_INPUTS, study_counts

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
    "relative_extreme_rain": ("Three-day rainfall extreme", "Short-duration rainfall extreme relative to local conditions."),
    "impervious_fraction_300m_2017": ("Built-up fraction", "Fraction of impervious surface within 300 m."),
    "nearest_grip_road_m": ("Distance to roads", "Distance to the nearest mapped road."),
}

SCREEN = "Screen 2–15 predictor families"
RIVER = "Add river predictors"
WORK = TRANSFER / "work"
OUTPUTS = TRANSFER / "outputs"
INDIA = "India holdouts"
METRICS = {"Accuracy": "accuracy", "ROC-AUC": "roc_auc", "Flood F1": "f1"}
TRIALS = {
    RIVER: (
        {"river_predictor_trial/results": {"baseline": "15-family base", "add": "A", "replace": "Swap two"}},
        (),
    ),
    "Test annual rainfall, stream order and runoff": (
        {"india_abc_150k/results/B": {"baseline": "A", "B": "B"},
         "india_abc_150k/results/C": {"C": "C"}},
        ("india_150k_ABC_12_sites.csv",),
    ),
    "Group hydrology and soil predictors": (
        {"india_def_150k/results": {"baseline": "A", "D": "D", "E": "E", "F": "F"}},
        ("india_150k_DEF_12_sites.csv",),
    ),
    "Remove rainfall, aspect or curvature": (
        {"india_def_150k/results/no_annual_rain": {"baseline": "D", "D_no_rain": "D_no_rain"},
         "india_def_150k/results/aspect_curvature": {"no_aspect": "no_aspect", "no_curvature": "no_curvature"}},
        ("india_150k_D_no_annual_rain_10_sites.csv", "india_150k_aspect_curvature_10_sites.csv"),
    ),
    "Add water distance, drainage or soil": (
        {"india_def_150k/results/single_additions": {
             "baseline": "A", "A_water": "A_water", "A_drainage": "A_drainage", "A_soil": "A_soil"},
         "india_def_150k/results/water_and_drainage": {"A_water_drainage": "A_water_drainage"}},
        ("india_150k_A_single_additions_10_sites.csv", "india_150k_A_water_and_drainage_10_sites.csv"),
    ),
    "Add built-up cover or roads": (
        {"india_a_urban_predictors/built/results": {"baseline": "A", "A_built": "A_built"},
         "india_a_urban_predictors/roads/results": {"A_roads": "A_roads"}},
        ("india_150k_A_urban_predictors_4_sites.csv",),
    ),
}
VARIANT_NAMES = {
    "A": "A · Base", "B": "B · Remove annual rainfall", "C": "C · Add stream order and runoff",
    "D": "D · Add five", "E": "E · Remove three", "F": "F · Add rainfall extreme",
    "D_no_rain": "D · Remove rainfall", "no_aspect": "Also remove aspect",
    "no_curvature": "Also remove curvature", "A_water": "Add persistent water distance",
    "A_drainage": "Add drainage density", "A_soil": "Add soil conductivity",
    "A_water_drainage": "Add water distance and drainage", "A_built": "Add built-up cover",
    "A_roads": "Add road distance",
}
SITE_NAMES = SITES | {
    "yangon": "Yangon, Myanmar", "sylhet": "Sylhet, Bangladesh", "shebelle": "Shebelle, Somalia",
    "italy": "Forlì, Italy", "oman": "Al Mudhaibi, Oman", "demak": "Semarang–Demak, Indonesia",
    "yom": "Yom River, Thailand", "busan": "Busan, South Korea",
}
SCREEN_INPUTS = {
    2: ["elevation", "slope"],
    7: ["elevation", "slope", "aspect_east", "curvature", "twi", "spi", "distance_to_river"],
}
SCREEN_INPUTS[11] = SCREEN_INPUTS[7] + ["ndvi", "land_cover", "rainfall", "soil_texture"]
SCREEN_INPUTS[15] = SCREEN_INPUTS[11] + ["hand", "relative_elevation_300m", "relief_300m", "channel_fraction_1km"]
def families(columns):
    return [column for column in columns if column != "aspect_north"]


def family_name(column):
    return PREDICTORS.get(column, (column.replace("_", " ").capitalize(),))[0]


def predictor_trials(stage):
    if stage == SCREEN:
        source = WORK / "locked_transfer/results/india_candidate_scores.csv"
        scores = read_csv(source).sort_values("f1", ascending=False).drop_duplicates("size").sort_values("size")
        ids = scores["size"].map(lambda size: f"{size} families")
        sets = {key: SCREEN_INPUTS[size] for key, size in zip(ids, scores["size"])}
        return scores.assign(variant=ids, site=INDIA), sets

    runs, files = TRIALS[stage]
    sets, tables = {}, []
    for run, keys in runs.items():
        directory = WORK / run
        lock = json.loads((directory / "india_model_lock.json").read_text())["models"]
        sets.update({name: families(lock[key]["columns"]) for key, name in keys.items()})
        scores = read_csv(directory / "india_holdout_scores.csv")
        scores = scores.loc[scores.model_key.isin(keys)].groupby("model_key")[["cutoff", *METRICS.values()]].mean()
        tables.append(scores.rename(index=keys).rename_axis("variant").reset_index().assign(site=INDIA))
    if stage == RIVER:
        scores = read_csv(WORK / "river_predictor_trial/results/external_scores.csv")
        tables.append(scores.loc[scores.cutoff_policy.eq("india_locked")].assign(
            variant=scores.model_key.map(next(iter(runs.values()))), site=scores.region,
        ))
    for file in files:
        scores = read_csv(OUTPUTS / file)
        tables.append(scores.loc[scores.model.isin(sets)].rename(columns={"model": "variant"}))
    data = pd.concat(tables, ignore_index=True).drop_duplicates(["variant", "site"])
    return data, sets


def render_importance():
    st.subheader("Which predictors mattered most?")
    source = read_csv(DATA / "ae_predictor_importance.csv")
    drops = source.groupby(["family", "model"]).auc_drop.mean().unstack()
    controls, display = st.columns([3, 1], vertical_alignment="bottom")
    scope = controls.radio("Predictor group", ("All families", "Shared", "A only", "E only"),
                           horizontal=True, key="importance_scope")
    show_all = display.checkbox("Show all predictors", key="importance_all")
    if scope == "Shared":
        drops = drops.dropna()
    elif scope in ("A only", "E only"):
        model, other = ("A", "E") if scope == "A only" else ("E", "A")
        drops = drops.loc[drops[model].notna() & drops[other].isna()]
    drops = drops.assign(rank=drops.max(axis=1)).sort_values("rank")
    if not show_all:
        drops = drops.tail(12)
    figure = go.Figure()
    for model in ("E", "A"):
        values = drops[model].dropna()
        if len(values):
            figure.add_bar(x=values, y=values.index.map(family_name), orientation="h",
                           name=f"Model {model}", marker_color=MODEL_COLORS[model],
                           hovertemplate="%{y}<br>ROC-AUC loss %{x:.4f}<extra>%{fullData.name}</extra>")
    names = drops.index.map(family_name).tolist()
    figure.update_layout(
        barmode="group", height=max(270, 32 * len(drops) + 100),
        margin={"l": 0, "r": 12, "t": 48, "b": 42},
        xaxis_title="ROC-AUC drop",
        legend={"orientation": "h", "traceorder": "reversed", "xref": "container", "x": 0, "xanchor": "left",
                "yref": "container", "y": 1, "yanchor": "top"},
        yaxis={"categoryorder": "array", "categoryarray": names,
               "tickvals": names, "ticktext": ["<br>".join(wrap(name, 24)) for name in names],
               "automargin": True},
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="ae_importance")
    st.caption("Each family was shuffled within held-out event groups across the five folds. "
               "Longer bars indicate a larger ROC-AUC loss. Correlated predictors can share importance. "
               "Aspect was shuffled as one family.")


def render_predictor_comparison():
    st.subheader("How the predictor sets changed")
    left, right = st.columns([1.4, 1])
    stage = left.selectbox("Predictor experiment", [SCREEN, *TRIALS], key="predictor_stage")
    metric = right.radio("Metric", list(METRICS), horizontal=True, key="predictor_metric")
    results, sets = predictor_trials(stage)
    sites = [INDIA, *[site for site in SITE_NAMES if site in set(results.site)]]
    filters, evaluation = st.columns([1.4, 1])
    available = sorted(set().union(*sets.values()), key=family_name)
    picked = filters.multiselect("Show sets containing these predictors", available, format_func=family_name,
                                 key=f"predictor_families_{stage}")
    site = evaluation.selectbox("Score on", sites, format_func=lambda value: SITE_NAMES.get(value, value),
                                key=f"predictor_site_{stage}")
    selected = [key for key, columns in sets.items() if set(picked).issubset(columns)]
    scores = results.loc[results.site.eq(site)].set_index("variant")
    scores = scores.reindex([key for key in selected if key in scores.index]).copy()
    if stage == SCREEN:
        st.caption("This screen used the original four events and 32,000 rows. Each point uses the cutoff saved for that run.")
    else:
        st.caption("These trials used 150,000 rows. India scores average the original three regional holdouts, "
                   "and each point uses its saved cutoff.")
    if scores.empty:
        st.caption("No saved run in this experiment uses that predictor combination for this evaluation.")
        return
    scores["Variant"] = scores.index.map(lambda key: VARIANT_NAMES.get(key, key))
    scores["Families"] = [len(sets[key]) for key in scores.index]
    figure = px.line(scores, x="Variant", y=METRICS[metric], markers=True, hover_data=["Families", "cutoff"])
    figure.update_traces(line={"color": MODEL_COLORS["E"], "width": 2},
                         hovertemplate="%{x}<br>" + metric + " %{y:.4f}<br>Families %{customdata[0]}"
                                       "<br>Cutoff %{customdata[1]:.2f}<extra></extra>")
    figure.update_layout(height=345, margin={"l": 0, "r": 15, "t": 10, "b": 40},
                         xaxis_title=None, yaxis_title=metric)
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="predictor_comparison")
    table = scores[["Variant", "Families", *METRICS.values(), "cutoff"]].rename(
        columns={**{column: label for label, column in METRICS.items()}, "cutoff": "Cutoff"},
    )
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Accuracy": st.column_config.NumberColumn(format="percent"),
        "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
        "Flood F1": st.column_config.NumberColumn(format="%.4f"),
        "Cutoff": st.column_config.NumberColumn(format="%.2f"),
    })
    with st.expander("Inspect the inputs in a saved run"):
        variant = st.selectbox("Predictor set", scores.index.tolist(),
                               format_func=lambda key: VARIANT_NAMES.get(key, key),
                               key=f"predictor_variant_{stage}")
        baseline = next(iter(sets))
        for title, keys in (
            ("Added", set(sets[variant]) - set(sets[baseline])),
            ("Removed", set(sets[baseline]) - set(sets[variant])),
        ):
            if keys:
                st.write(f"**{title} vs {VARIANT_NAMES.get(baseline, baseline)}** · "
                         + ", ".join(sorted(map(family_name, keys))))
        st.write(", ".join(map(family_name, sets[variant])))


def render_inputs():
    with st.expander("Explore model inputs"):
        inputs = {model: set(MODEL_MANIFEST["models"][model]["columns"]) & PREDICTORS.keys() for model in ("A", "E")}
        a, e = inputs.values()
        groups = {
            "All families": a | e, "Shared": a & e,
            "A only": a - e, "E only": e - a,
        }
        if st.toggle("Include Extra Trees 100k", key="predictor_baseline"):
            baseline = set(json.loads(BASELINE_LOCK.read_text())["features"]) & PREDICTORS.keys()
            inputs["100k"] = baseline
            groups = {"All families": a | e | baseline, "Shared by all": a & e & baseline,
                      "Used by 100k": baseline, "A adds vs 100k": a - baseline, "E adds vs 100k": e - baseline}
            st.caption(f"Extra Trees 100k uses {len(baseline)} families. It shares {len(a & baseline)} with A "
                       f"and {len(e & baseline)} with E.")
        group = st.radio("Predictor membership", list(groups), horizontal=True, key="predictor_membership")
        input_ids = [key for key in PREDICTORS if key in groups[group]]
        rows = [
            {"Predictor family": PREDICTORS[key][0],
             **{MODEL_LABELS[model]: "Yes" if key in families else "—" for model, families in inputs.items()},
             "What it measures": PREDICTORS[key][1]}
            for key in input_ids
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Aspect counts once where it is encoded as separate east and north components.")
    with st.expander("Compare inputs across 10 external studies"):
        st.caption(
            f"The 10 studies use {len(STUDY_INPUTS)} distinct predictor concepts. "
            f"{len(STUDY_INPUTS & RELEASED_INPUTS)} appear in A or E and "
            f"{len(STUDY_INPUTS - RELEASED_INPUTS)} appear outside both released models."
        )
        st.dataframe(pd.DataFrame([
            {"Site": study["site"], **study_counts(study)} for study in STUDIES
        ]), hide_index=True, width="stretch")
        study = st.selectbox("Inspect a study", STUDIES, format_func=lambda item: item["site"],
                             key="reference_predictors")
        table = pd.DataFrame([
            {"Study predictor": label,
             "Model A": family_name(concept) if concept in A_INPUTS else "—",
             "Model E": family_name(concept) if concept in E_INPUTS else "—"}
            for concept, label in study["inputs"].items()
        ])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Matches are by predictor concept. Source layers, dates, units, or formulas can differ. "
                   + study["note"])
        links = f'[{study["study"]}]({study["source"]}) · {study["evidence"]}'
        if "archive" in study:
            links += f' · [Feature archive]({study["archive"]})'
        st.markdown(links)
        st.markdown(f"[Original India predictor list]({REPOSITORY}#4-predictor-variables)")


def render_predictors():
    st.title("Predictors")
    render_importance()
    render_inputs()
    render_predictor_comparison()
