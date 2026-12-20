"""Browse the published PNGs and PDF figures by research question."""

from base64 import b64encode
from collections import defaultdict
from io import BytesIO

from PIL import Image
import streamlit as st
from streamlit.components.v2 import component

from dashboard.data_sources import DATA, FIGURES, REPOSITORY, ROOT, TRANSFER

GROUPS = {
    "Susceptibility maps": {
        "ae_susceptibility_external": "External sites · A and E score maps",
        "ae_cutoff_agreement_external": "External sites · Locked-cutoff agreement",
        "ae_external_laos": "Nam Ngum · Detailed A and E maps",
        "ae_external_yeoju": "Yeoju · Detailed A and E maps",
        "ae_external_england": "Lower Severn · Detailed A and E maps",
        "ae_external_sao_paulo": "São Paulo · Detailed A and E maps",
        "ae_external_oman": "Al Mudhaibi · Detailed A and E maps",
        "ae_susceptibility_india": "India · A and E score maps",
        "ae_cutoff_agreement_india": "India · Locked-cutoff agreement",
        "m21_susceptibility_all_events": "Original M21 · Four India events",
        "m21_susceptibility_assam_2020": "Original M21 · Assam 2020",
        "m21_susceptibility_assam_2022": "Original M21 · Assam 2022",
        "m21_susceptibility_bihar_2020": "Original M21 · Bihar 2020",
        "m21_susceptibility_kerala_2018": "Original M21 · Kerala 2018",
        "m21_block_cv_susceptibility_points": "Original M21 · Spatial holdout point scores",
    },
    "Cutoff map comparisons": {
        "ae_cutoff_comparison_yeoju": "Yeoju · India-locked and test-sample cutoffs",
        "ae_cutoff_comparison_england": "Lower Severn · India-locked and test-sample cutoffs",
        "ae_cutoff_comparison_sao_paulo": "São Paulo · India-locked and test-sample cutoffs",
        "ae_cutoff_comparison_oman": "Al Mudhaibi · India-locked and test-sample cutoffs",
    },
    "Extra Trees 100k maps": {
        "extra_trees_100k_grid_coverage": "A, E and 100k · Grid coverage at India-locked cutoffs",
        "extra_trees_100k_yeoju": "Yeoju · Extra Trees 100k susceptibility",
        "extra_trees_100k_england": "Lower Severn · Extra Trees 100k susceptibility",
        "extra_trees_100k_sao_paulo": "São Paulo · Extra Trees 100k susceptibility",
        "extra_trees_100k_oman": "Al Mudhaibi · Extra Trees 100k susceptibility",
    },
    "Training data and validation": {
        "ae_india_training_coverage": "Indian training coverage · 32,000 to 150,000 rows",
        "16_dataset_class_balance": "Original dataset · Reference label balance",
        "17_sample_location_reference_labels": "Original dataset · Reference label locations",
        "18_event_dataset_profile": "Original dataset · Samples and reference labels by event",
        "19_evaluation_protocol": "Original evaluation · Spatial and event holdouts",
        "study_windows": "Original India study · Sampling windows",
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
        "ae_bonn_2021_benchmark": "Bonn 2021 · Additional locked A/E transfer test",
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
        "external_cutoff_accuracy_gains": "External sites · Accuracy gained from test-sample cutoffs",
        "external_cutoff_accuracy_curves": "Four external sites · Accuracy across score cutoffs",
        "ae_150k_predictor_importance": "150k A and E · Held-out predictor importance",
        "india_predictor_trial_scores": "India · Scores across predictor trials",
        "external_predictor_overlap": "External studies · Predictor overlap with A and E",
        "ae_india_45_event_cutoff_curves": "150k A and E · Cutoffs across 45 event groups",
        "m21_feature_importance_comparison": "Original M21 · Permutation importance",
        "14_threshold_sensitivity": "Original study · Threshold sensitivity",
        "15_event_calibration": "Original study · Event calibration",
    },
}

CAPTIONS = {
    "external_cutoff_accuracy_gains": "Compare the accuracy gains in percentage points from choosing a cutoff on each labeled test sample.",
    "external_cutoff_accuracy_curves": "Compare the circles for India-locked cutoffs with the diamonds for cutoffs that maximize accuracy on the labeled test samples.",
    "ae_150k_predictor_importance": "Longer bars show a larger ROC-AUC drop when a predictor family is shuffled within the held-out India events.",
    "india_predictor_trial_scores": "Follow score changes within each experiment. The four-event screen and the 150k trials used different samples and holdouts.",
    "external_predictor_overlap": "Read the green bars to see how many input concepts each study shares with either released model.",
    "ae_india_45_event_cutoff_curves": "Follow the dashed lines to find the flood recall and false-alarm rates at the released cutoffs.",
    "ae_bonn_2021_benchmark": "Compare floods caught, missed floods, and false alarms on the same balanced Bonn sample.",
    "ae_susceptibility_external": "Compare A and E at each site on the same 0–1 susceptibility scale.",
    "ae_cutoff_agreement_external": "Use the legend to find where both models flag a cell and where only A or E does.",
    "ae_cutoff_comparison_yeoju": "Compare how much more of Yeoju both models flag at the lower test-sample cutoffs.",
    "ae_cutoff_comparison_england": "See how much of the Lower Severn remains flagged by both models at the higher test-sample cutoffs.",
    "ae_cutoff_comparison_sao_paulo": "Follow the additional cells flagged in São Paulo as the cutoffs come down.",
    "ae_cutoff_comparison_oman": "Look for the parts of Al Mudhaibi both models still flag after raising the cutoffs.",
    "extra_trees_100k_grid_coverage": "Compare the share of the same valid cells each model flags at its own India-locked cutoff.",
    "extra_trees_100k_yeoju": "Follow the river corridors from the continuous 100k scores to the cells flagged above 0.26.",
    "extra_trees_100k_england": "Look for the parts of the Lower Severn valley flagged by Extra Trees 100k above 0.26.",
    "extra_trees_100k_sao_paulo": "Compare the higher susceptibility scores with the urban and river cells flagged above 0.26.",
    "extra_trees_100k_oman": "Check how much of the mapped Oman grid exceeds the 100k model's India-locked 0.26 cutoff.",
    "ae_external_laos": "Compare the Nam Ngum score maps, then look for A-only and E-only cells in the right panel.",
    "ae_external_yeoju": "Follow the high-score corridors in both maps and check where their cutoff decisions diverge.",
    "ae_external_england": "Trace the Lower Severn’s high-score corridors and use the agreement map to locate differences.",
    "ae_external_sao_paulo": "Compare the scores along the river network and check where the two models make different flood calls.",
    "ae_external_oman": "Compare the continuous scores across Al Mudhaibi with the agreement map at A’s 0.24 and E’s 0.25 cutoffs.",
    "ae_susceptibility_india": "Compare how A and E score Assam, Bihar, and Kerala on the shared color scale.",
    "ae_cutoff_agreement_india": "Look for purple areas where both models exceed their locked cutoffs and single-model areas along the edges.",
    "m21_susceptibility_all_events": "Use the shared color scale to compare M21’s high-score areas across the four original events.",
    "m21_susceptibility_assam_2020": "Follow the warmer colors around the broad river corridor and into the surrounding floodplain.",
    "m21_susceptibility_assam_2022": "Look for high-score bands along the river corridor within the shared Assam map window.",
    "m21_susceptibility_bihar_2020": "Look for narrow drainage patterns within the broader areas of high susceptibility scores.",
    "m21_susceptibility_kerala_2018": "Find the compact clusters with the highest scores and their contrast with the surrounding area.",
    "m21_block_cv_susceptibility_points": "Each dot shows M21’s score at a sample in a spatial block withheld during validation.",
    "ae_india_training_coverage": "The map shows where samples were taken, and the line tracks growth from 32,000 to 150,000 rows.",
    "16_dataset_class_balance": "Compare the flood and dry reference-label counts in the original training sample.",
    "17_sample_location_reference_labels": "Compare where flood and dry reference samples from Sentinel-1 are clustered.",
    "18_event_dataset_profile": "Use the bars for sample counts and the line for the fraction labeled flooded in each event.",
    "19_evaluation_protocol": "Compare the two test designs, withholding spatial blocks or withholding an entire flood event.",
    "study_windows": "Find the shared Assam window for 2020 and 2022 and the separate Bihar and Kerala windows.",
    "m21_radar_comparison": "Look at the gap between the spatial and event validation traces for each M21 metric.",
    "01_event_auc_leaderboard": "Longer bars show higher mean event ROC-AUC, and error bars show variability across floods.",
    "02_spatial_vs_event_auc": "Points below the diagonal scored lower when tested on whole unseen events than on held-out spatial blocks.",
    "03_model_metrics_heatmap": "Scan across each row to see how a model’s AUC, F1, and IoU change between validation designs.",
    "04_finalist_metrics": "Compare finalist bars by metric, especially where higher flood recall comes with lower precision.",
    "05_metric_ranks": "Follow each model’s row to see how its rank shifts among event ROC-AUC, F1, and IoU.",
    "20_finalist_scorecard": "Read across each row to compare a finalist’s spatial ROC-AUC with its held-out event scores.",
    "ae_external_benchmark_metrics": "Compare A and E within each site across accuracy, ROC-AUC, and flood F1.",
    "event_auc_comparison": "Compare logistic regression, H2, and M21 on each event and notice the lower scores in Bihar.",
    "ae_external_error_rates": "Compare missed floods and false alarms across sites, using the labeled denominators for context.",
    "sao_paulo_model_errors": "Look for clusters of missed floods and false alarms and see which shift in the A/E blend trial.",
    "06_event_auc_heatmap": "Scan down each event column to see whether several models struggled on the same flood.",
    "07_finalists_by_event": "Compare finalist order across panels to see whether the same model leads on each flood.",
    "08_event_auc_variability": "Look for models with both high mean ROC-AUC and small variation across held-out floods.",
    "09_generalization_gap": "A larger positive bar means a greater ROC-AUC drop from spatial to event validation.",
    "10_finalist_event_profiles": "Follow a model’s line across events to see where its AUC, F1, and IoU rise or fall together.",
    "11_event_confusion_matrices": "At cutoff 0.50, compare false alarms in the upper right and missed floods in the lower left.",
    "12_event_roc_curves": "Compare how much flood recall each model achieves at low false-alarm rates.",
    "13_event_precision_recall_curves": "Look for curves that keep precision high as they capture more of the labeled floods.",
    "m21_feature_importance_comparison": "Longer bars show a larger ROC-AUC loss when a predictor is shuffled. Compare the two validation designs.",
    "14_threshold_sensitivity": "As the cutoff moves, look for the balance between precision and recall and where flood F1 peaks.",
    "15_event_calibration": "Curves closer to the diagonal have scores that better match the observed flood frequency.",
}
FIGURE_ZOOM_LEVELS = (100, 150, 200, 300, 400)

figure_grid = component(
    "research_figure_gallery",
    html='<div class="figure-grid" aria-label="Figure thumbnails"></div>',
    css="""
        .figure-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(min(100%, 220px), 1fr));
            gap: 0.85rem;
        }
        .figure-card {
            display: flex;
            flex-direction: column;
            gap: 0.65rem;
            padding: 0.55rem 0.55rem 0.7rem;
            border: 1px solid var(--st-border-color, #ccd5dc);
            border-radius: 0.6rem;
            background: var(--st-secondary-background-color);
            color: var(--st-text-color);
            font: inherit;
            text-align: left;
            cursor: zoom-in;
        }
        .figure-card:hover, .figure-card:focus-visible {
            outline: 2px solid var(--st-primary-color);
            outline-offset: 1px;
        }
        .figure-preview {
            display: grid;
            place-items: center;
            aspect-ratio: 4 / 3;
            width: 100%;
            overflow: hidden;
            border-radius: 0.3rem;
            background: #fff;
            color: #526575;
        }
        .figure-preview img { width: 100%; height: 100%; object-fit: contain; }
        .figure-title { padding-inline: 0.2rem; font-size: 0.9rem; font-weight: 600; }
    """,
    js="""
        export default function({ parentElement, data, setTriggerValue }) {
            const grid = parentElement.querySelector('.figure-grid');
            const cards = data.map(({ title, thumbnail }) => {
                const card = document.createElement('button');
                card.type = 'button';
                card.className = 'figure-card';
                card.setAttribute('aria-label', `Enlarge ${title}`);
                card.setAttribute('aria-haspopup', 'dialog');
                card.onclick = () => setTriggerValue('selected', title);

                const preview = document.createElement('span');
                preview.className = 'figure-preview';
                if (thumbnail) {
                    const image = document.createElement('img');
                    image.src = thumbnail;
                    image.alt = '';
                    image.loading = 'lazy';
                    preview.append(image);
                } else {
                    preview.textContent = 'PDF';
                }

                const heading = document.createElement('span');
                heading.className = 'figure-title';
                heading.textContent = title;
                card.append(preview, heading);
                return card;
            });
            grid.replaceChildren(...cards);
        }
    """,
)

figure_pan = component(
    "research_figure_pan",
    js="""
        export default function({ parentElement, data }) {
            const host = parentElement.getRootNode().host ?? parentElement;
            const viewport = host.closest(`.st-key-${data}`);
            if (!viewport) return;

            const listeners = new AbortController();
            const options = { signal: listeners.signal };
            let drag = null;
            viewport.classList.add('figure-pannable');
            viewport.addEventListener('pointerdown', event => {
                if (event.button !== 0 || event.pointerType === 'touch' ||
                    !event.target.matches('[data-testid="stImage"] img')) return;
                if (viewport.scrollWidth <= viewport.clientWidth &&
                    viewport.scrollHeight <= viewport.clientHeight) return;

                drag = { id: event.pointerId, x: event.clientX, y: event.clientY,
                         left: viewport.scrollLeft, top: viewport.scrollTop };
                viewport.setPointerCapture(drag.id);
                viewport.classList.add('figure-panning');
                event.preventDefault();
            }, options);
            viewport.addEventListener('pointermove', event => {
                if (drag?.id !== event.pointerId) return;
                viewport.scrollLeft = drag.left + drag.x - event.clientX;
                viewport.scrollTop = drag.top + drag.y - event.clientY;
            }, options);
            viewport.addEventListener('lostpointercapture', event => {
                if (drag?.id !== event.pointerId) return;
                drag = null;
                viewport.classList.remove('figure-panning');
            }, options);

            return () => {
                listeners.abort();
                if (drag && viewport.hasPointerCapture(drag.id)) viewport.releasePointerCapture(drag.id);
                viewport.classList.remove('figure-pannable', 'figure-panning');
            };
        }
    """,
)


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


def preview_path(files):
    if ".png" in files:
        return files[".png"]
    rendered = DATA / "figure_previews" / files[".pdf"].with_suffix(".png").name
    return rendered if rendered.is_file() else None


@st.cache_data(show_spinner=False)
def thumbnail_url(path):
    with Image.open(path) as source:
        source.thumbnail((420, 285))
        source = source.convert("RGBA")
        preview = Image.new("RGB", source.size, "white")
        preview.paste(source, mask=source.getchannel("A"))
    content = BytesIO()
    preview.save(content, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + b64encode(content.getvalue()).decode("ascii")


def select_enlarged_figure(index):
    st.session_state.enlarged_figure_index = index
    select_figure_zoom(0)


def select_figure_zoom(step):
    st.session_state.figure_zoom_step = step


def render_zoomable_figure(path, index):
    step = st.session_state.get("figure_zoom_step", 0)
    last = len(FIGURE_ZOOM_LEVELS) - 1
    zoom = FIGURE_ZOOM_LEVELS[step]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Zoom out", key="figure_zoom_out", disabled=step == 0,
                  on_click=select_figure_zoom, args=(max(0, step - 1),))
        st.caption(f"{zoom}%")
        st.button("Zoom in", key="figure_zoom_in", disabled=step == last,
                  on_click=select_figure_zoom, args=(min(last, step + 1),))
        st.button("Fit", key="figure_zoom_fit", disabled=step == 0,
                  help="Fit the whole figure in the viewer", on_click=select_figure_zoom, args=(0,))

    with Image.open(path) as image:
        width, height = image.size
    scale_ratio = width / height * zoom / 100
    viewport = f"figure_viewport_{index}"
    st.html(f"""<style>
        .st-key-{viewport} {{
            --figure-height: min(58vh, 480px);
            max-height: var(--figure-height);
            overflow: auto;
        }}
        .st-key-{viewport} > [data-testid="stElementContainer"]:first-child {{
            width: min({zoom}%, calc(var(--figure-height) * {scale_ratio:.8f})) !important;
            max-width: none !important;
            flex: none;
            margin-inline: auto;
        }}
        .st-key-{viewport} [data-testid="stImage"],
        .st-key-{viewport} [data-testid="stImage"] img {{ width: 100% !important; }}
        .st-key-{viewport}.figure-pannable img {{ cursor: grab; user-select: none; }}
        .st-key-{viewport}.figure-panning,
        .st-key-{viewport}.figure-panning img {{ cursor: grabbing; }}
    </style>""")
    with st.container(key=viewport, gap=None):
        st.image(path, width=width if step else "stretch")
        if step:
            figure_pan(data=viewport, key=f"{viewport}_pan")


def render_enlarged_figure(figures):
    index = st.session_state.enlarged_figure_index
    last = len(figures) - 1
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Previous", key="figure_previous", disabled=index == 0, shortcut="Left",
                  on_click=select_enlarged_figure, args=(max(0, index - 1),))
        st.caption(f"{index + 1} of {len(figures)}")
        st.button("Next", key="figure_next", disabled=index == last, shortcut="Right",
                  on_click=select_enlarged_figure, args=(min(last, index + 1),))

    title, files = figures[index]
    st.subheader(title)
    stem = next(iter(files.values())).stem
    if stem in CAPTIONS:
        st.caption(CAPTIONS[stem])
    preview = preview_path(files)
    if preview is not None:
        render_zoomable_figure(preview, index)
    with st.container(horizontal=True):
        if ".png" in files:
            path = files[".png"]
            st.download_button("Download PNG", path.read_bytes(), file_name=path.name, mime="image/png", on_click="ignore")
        if ".pdf" in files:
            path = files[".pdf"]
            if ".png" not in files:
                url = f"{REPOSITORY}/blob/main/{path.relative_to(ROOT).as_posix()}"
                st.link_button("View PDF on GitHub", url)
            st.download_button("Download PDF", path.read_bytes(), file_name=path.name, mime="application/pdf", on_click="ignore")


def render_figures():
    st.title("Research figures")
    st.write("Browse the original India study, the 150k training expansion, and the four external comparisons.")
    groups = catalog()
    if not groups:
        st.info("Figures will appear here when the project figure files are available.")
        return
    category = st.selectbox("Figure section", list(groups), key="figure_section")
    st.caption("Select a thumbnail to enlarge the figure and read what to look for.")
    figures = groups[category]
    cards = []
    for title, files in figures.items():
        preview = preview_path(files)
        cards.append({"title": title, "thumbnail": thumbnail_url(preview) if preview is not None else None})
    result = figure_grid(data=cards, key=f"figure_grid_{category}", on_selected_change=lambda: None)
    if result.selected in figures:
        select_enlarged_figure(list(figures).index(result.selected))
        st.dialog(category, width="large")(render_enlarged_figure)(tuple(figures.items()))
