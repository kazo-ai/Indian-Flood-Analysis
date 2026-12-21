"""Data paths and published model metadata for the dashboard."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TRANSFER = ROOT / "research" / "flood-transfer"
EXTENDED_100K_RESULTS = TRANSFER / "outputs" / "extra_trees_100k_additional_sites.csv"
BASELINE_LOCK = TRANSFER / "work/india_events_100k/results/india_model_lock.json"
BASELINE_MAP_VALIDATION = TRANSFER / "outputs" / "extra_trees_100k_map_validation.json"
DATA = Path(__file__).resolve().parent / "data"
REPOSITORY = "https://github.com/kazo-ai/Indian-Flood-Analysis"
RELEASE = f"{REPOSITORY}/releases/download/flood-transfer-models-v1"

SITES = {
    "laos": "Nam Ngum, Laos",
    "yeoju": "Yeoju, South Korea",
    "england": "Lower Severn, England",
    "sao_paulo": "São Paulo, Brazil",
}
MODEL_COLORS = {"A": "#B45128", "E": "#147078"}
SCORECARD_COLORS = {**MODEL_COLORS, "100k": "#7750A0"}
MODEL_LABELS = {"A": "Model A", "E": "Model E", "100k": "Extra Trees 100k"}
SCORECARD_CUTOFF_CURVES = DATA / "external_cutoff_curves.csv"
TEST_CUTOFF_TRADEOFF_CURVES = DATA / "test_cutoff_tradeoff_curves.csv"
M21 = "M21 Extra Trees"
H2 = "H2 Soft-Voting (RF+XGB+MLP)"
MODEL_MANIFEST = json.loads((TRANSFER / "models.json").read_text())
EXTERNAL_MAP_VALIDATION = TRANSFER / "outputs" / "ae_external_map_validation.json"


@st.cache_data(show_spinner=False)
def read_csv(path):
    return pd.read_csv(path, low_memory=False)


def load_optional_csv(path):
    return read_csv(path) if Path(path).is_file() else None


def external_map_region(site):
    return json.loads(EXTERNAL_MAP_VALIDATION.read_text())["regions"][site]


def raster_download(site, model):
    if model == "100k":
        filename = json.loads(BASELINE_MAP_VALIDATION.read_text())["regions"][site]["raster"]
    else:
        filename = external_map_region(site)["models"][model]["raster"]
    return f"{RELEASE}/{filename}"
