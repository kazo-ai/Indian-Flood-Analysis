"""Render an A/E swipe comparison using the published preview grid."""

from base64 import b64encode
from math import cos, radians
from pathlib import Path

import numpy as np
from plotly.colors import sample_colorscale
from streamlit.components.v2 import component

from dashboard.data_sources import MODEL_MANIFEST


ASSETS = Path(__file__).with_name("swipe")
PALETTE = np.rint(255 * np.array(sample_colorscale("YlOrRd", 256, colortype="tuple"))).astype(int).tolist()
swipe_component = component(
    "ae_raster_swipe",
    html=(ASSETS / "map.html").read_text(encoding="utf-8"),
    css=(ASSETS / "map.css").read_text(encoding="utf-8"),
    js=(ASSETS / "map.js").read_text(encoding="utf-8"),
)


def swipe_payload(preview):
    lon, lat = preview["lon"], preview["lat"]
    return {
        "lon": lon.tolist(),
        "lat": lat.tolist(),
        "aspect": float(np.ptp(lon) * cos(radians(lat.mean())) / np.ptp(lat)),
        "scores": {
            model: b64encode(np.ascontiguousarray(preview[model], dtype="<f8").tobytes()).decode("ascii")
            for model in ("A", "E")
        },
        "cutoffs": {model: MODEL_MANIFEST["models"][model]["cutoff"] for model in ("A", "E")},
        "palette": PALETTE,
    }


def render_swipe_map(site, preview):
    swipe_component(data=swipe_payload(preview), key=f"ae_swipe_{site}")
