"""Browse the published PNGs and PDF figures by research question."""

from collections import defaultdict

import streamlit as st

from dashboard.data_sources import FIGURES, REPOSITORY, ROOT, TRANSFER

GROUPS = {
    "Susceptibility maps": {
        "ae_susceptibility_external": "External sites · A and E score maps",
        "ae_cutoff_agreement_external": "External sites · Locked-cutoff agreement",
        "ae_external_laos": "Nam Ngum · Detailed A and E maps",
        "ae_external_yeoju": "Yeoju · Detailed A and E maps",
        "ae_external_england": "Lower Severn · Detailed A and E maps",
        "ae_external_sao_paulo": "São Paulo · Detailed A and E maps",
        "ae_susceptibility_india": "India · A and E score maps",
        "ae_cutoff_agreement_india": "India · Locked-cutoff agreement",
        "m21_susceptibility_all_events": "Original M21 · Four India events",
        "m21_susceptibility_assam_2020": "Original M21 · Assam 2020",
        "m21_susceptibility_assam_2022": "Original M21 · Assam 2022",
        "m21_susceptibility_bihar_2020": "Original M21 · Bihar 2020",
        "m21_susceptibility_kerala_2018": "Original M21 · Kerala 2018",
        "m21_block_cv_susceptibility_points": "Original M21 · Spatial holdout point scores",
    },
    "Training data and validation": {
        "ae_india_training_coverage": "Indian training coverage · 32,000 to 150,000 rows",
        "16_dataset_class_balance": "Original dataset · Reference label balance",
        "17_sample_location_reference_labels": "Original dataset · Reference label locations",
        "18_event_dataset_profile": "Original dataset · Samples and reference labels by event",
        "19_evaluation_protocol": "Original evaluation · Spatial and event holdouts",
        "study_windows": "External studies · Sampling windows",
        "m21_radar_comparison": "Original M21 · Radar comparison",
    },
    "Model comparison": {
        "01_event_auc_leaderboard": "Original study · Held-out event ROC-AUC leaderboard",
        "02_spatial_vs_event_auc": "Original study · Spatial versus event ROC-AUC",
        "03_model_metrics_heatmap": "Original study · Model metrics heatmap",
        "04_finalist_metrics": "Original study · Finalist metrics",
        "05_metric_ranks": "Original study · Metric ranks",
        "20_finalist_scorecard": "Original study · Finalist scorecard",
        "ae_external_benchmark_metrics": "External A and E · Accuracy, ROC-AUC, and flood F1",
        "event_auc_comparison": "Archived event ROC-AUC comparison",
    },
    "Generalization and errors": {
        "ae_external_error_rates": "External A and E · Missed floods and false alarms",
        "sao_paulo_model_errors": "São Paulo · Point errors and the A/E blend trial",
        "06_event_auc_heatmap": "Original study · ROC-AUC by held-out event",
        "07_finalists_by_event": "Original study · Finalists by event",
        "08_event_auc_variability": "Original study · Event ROC-AUC variability",
        "09_generalization_gap": "Original study · Spatial-to-event generalization gap",
        "10_finalist_event_profiles": "Original study · Finalist event profiles",
        "11_event_confusion_matrices": "Original study · Event confusion matrices",
        "12_event_roc_curves": "Original study · Event ROC curves",
        "13_event_precision_recall_curves": "Original study · Event precision–recall curves",
    },
    "Predictors and cutoffs": {
        "m21_feature_importance_comparison": "Original M21 · Permutation importance",
        "14_threshold_sensitivity": "Original study · Threshold sensitivity",
        "15_event_calibration": "Original study · Event calibration",
    },
}


def catalog():
    files = defaultdict(dict)
    for directory in (FIGURES, TRANSFER / "outputs" / "figures"):
        for path in sorted(directory.glob("*")):
            if path.suffix.lower() in (".png", ".pdf"):
                files[path.stem].setdefault(path.suffix.lower(), path)
    groups = {}
    for label, titles in GROUPS.items():
        groups[label] = {title: files.pop(stem) for stem, title in titles.items() if stem in files}
    if files:
        groups["More figures"] = {stem.replace("_", " "): paths for stem, paths in files.items()}
    return {label: figures for label, figures in groups.items() if figures}


def render_figures():
    st.title("Research figures")
    st.write("Browse the original India study, the 150k training expansion, and the four external comparisons.")
    groups = catalog()
    if not groups:
        st.info("Figures will appear here when the project figure files are available.")
        return
    left, right = st.columns([1, 1.7])
    with left:
        category = st.selectbox("Figure section", list(groups), key="figure_section")
    with right:
        title = st.selectbox("Figure", list(groups[category]), key=f"figure_{category}")
    files = groups[category][title]
    st.subheader(title)
    if ".png" in files:
        path = files[".png"]
        st.image(path, width="stretch")
        st.download_button("Download PNG", path.read_bytes(), file_name=path.name, mime="image/png")
    if ".pdf" in files:
        path = files[".pdf"]
        if ".png" not in files:
            url = f"{REPOSITORY}/blob/main/{path.relative_to(ROOT).as_posix()}"
            st.link_button("View PDF on GitHub", url)
        st.download_button("Download PDF", path.read_bytes(), file_name=path.name, mime="application/pdf")
