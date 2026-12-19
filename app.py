import streamlit as st

from dashboard.appearance import theme_shortcut
from dashboard.figures import render_figures
from dashboard.methods import render_cutoffs, render_models
from dashboard.predictors import render_predictors
from dashboard.sites import render_sites
from dashboard.training import render_training

st.set_page_config(page_title="Flood Susceptibility Research", layout="wide")
st.markdown(
    "<style>.block-container{max-width:1400px;padding-top:3rem;}</style>",
    unsafe_allow_html=True,
)

page = st.navigation(
    [
        st.Page(render_sites, title="Compare sites", default=True),
        st.Page(render_models, title="Model selection", url_path="model-selection"),
        st.Page(render_predictors, title="Predictors", url_path="predictors-and-cutoffs"),
        st.Page(render_cutoffs, title="Cutoffs", url_path="cutoffs"),
        st.Page(render_figures, title="Research figures", url_path="research-figures"),
        st.Page("dashboard/original.py", title="Original India study", url_path="original-india-study"),
        st.Page(render_training, title="150k India study", url_path="india-150k-study"),
    ]
)
with st.sidebar:
    theme_shortcut(key="theme_shortcut")
page.run()
