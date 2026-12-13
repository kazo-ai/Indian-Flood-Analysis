"""Read measured NRSC map viewports and isolate the legend's flood color."""
import json
from pathlib import Path

import numpy as np
import pypdfium2
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
EARLIER = HERE.parent / "india_e_urban_hydrology/source"
MAPS = {
    "chennai": (EARLIER / "chennai.pdf", 0, "Layers", "red"),
    "delhi13": (SOURCE / "delhi13.pdf", 0, "Layer", "cyan"),
    "ahmedabad": (EARLIER / "vadodara.pdf", 2, "Pre", "orange"),
}


def render(name, path, page_index, map_name, color):
    pdf = PdfReader(path)
    page = pdf.pages[page_index]
    viewport = next(f.get_object() for f in page["/VP"] if f.get_object()["/Name"] == map_name)
    measure = viewport["/Measure"]
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    scale = min(4.0, 6600 / w, 6600 / h)
    document = pypdfium2.PdfDocument(path)
    image = np.asarray(document[page_index].render(scale=scale).to_pil())[:, :, :3]
    x1, y1, x2, y2 = [float(v) for v in viewport["/BBox"]]
    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))
    crop = image[round((h - ymax) * scale):round((h - ymin) * scale),
                 round(xmin * scale):round(xmax * scale)].astype(np.int16)
    red, green, blue = crop.transpose(2, 0, 1)
    if color == "cyan":
        mask = (red < 110) & (green > 165) & (blue > 175) & (green - red > 65)
    elif color == "orange":
        mask = (red > 180) & (green > 25) & (green < 158) & (blue < 95) & (red - green > 65)
    else:
        mask = (red > 167) & (red - green > 78) & (red - blue > 78)
    assert 0.0001 < mask.mean() < 0.4 and mask.dtype == bool
    np.savez_compressed(SOURCE / f"{name}_map.npz", colored=mask)
    data = dict(source_file=str(path.relative_to(HERE.parent)), pdf_page=page_index + 1, viewport=map_name,
                color=color, bbox=list(map(float, viewport["/BBox"])),
                gps=list(map(float, measure["/GPTS"])), local=list(map(float, measure["/LPTS"])),
                projection=measure["/GCS"]["/WKT"], image_shape=list(mask.shape))
    (SOURCE / f"{name}_map.json").write_text(json.dumps(data, indent=2) + "\n")
    print(name, "colored-map pixels", mask.sum(), "at", mask.shape, flush=True)


if __name__ == "__main__":
    for city, spec in MAPS.items():
        render(city, *spec)
