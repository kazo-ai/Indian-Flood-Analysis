from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "outputs"
NAVY = colors.HexColor("#112841")
TEAL = colors.HexColor("#087E83")
SLATE = colors.HexColor("#435971")
LIGHT = colors.HexColor("#E7EDF3")
BG = colors.HexColor("#F3F7FA")
WIDTH = A4[0] - 88
DOIS = {
    "Yangon": "10.1016/j.susgeo.2026.100025",
    "Laos": "10.1080/19475705.2024.2357650",
    "Yeoju": "10.1080/19475705.2026.2764487",
    "England": "10.1002/ail2.88",
    "Alappuzha": "10.1038/s41598-026-73239-7",
    "Shebelle": "10.1080/10106049.2026.2756764",
    "Italy": "10.5194/isprs-archives-L-M-1-2026-477-2026",
    "Malda": "10.1080/19475705.2024.2409202",
}
STYLES = {}
for name, size, leading, font, color in [
    ("title", 33, 35, "Helvetica-Bold", NAVY),
    ("page", 26, 29, "Helvetica-Bold", NAVY),
    ("sub", 14, 17, "Helvetica-Bold", NAVY),
    ("body", 10, 14.5, "Helvetica", NAVY),
    ("small", 8.5, 12, "Helvetica", SLATE),
    ("cell", 8.8, 12, "Helvetica", NAVY),
    ("cellhead", 8.6, 12, "Helvetica-Bold", colors.white),
    ("tag", 9, 13, "Helvetica-Bold", TEAL),
]:
    STYLES[name] = ParagraphStyle(name, fontName=font, fontSize=size, leading=leading, textColor=color)
for name in ("cell", "cellhead"):
    STYLES[name + "right"] = ParagraphStyle(name + "right", parent=STYLES[name], alignment=TA_RIGHT)


def p(s, style="body"):
    return Paragraph(s, STYLES[style])


def link(s, url):
    return f'<a href="{escape(url)}" color="#086B73"><u>{escape(s)}</u></a>'


def cite(s, label=None):
    return link(label or s, f"https://doi.org/{DOIS[s]}")


def add(text, style="body", space=9):
    STORY.extend((p(text, style), Spacer(1, space)))


def section(text):
    STORY.append(Spacer(1, 7))
    add(text, "sub", 7)


def page(kicker, title, first=False):
    if not first:
        STORY.append(PageBreak())
    add(kicker.upper(), "tag", 10)
    add(title, "title" if first else "page", 12)


def table(headers, rows, widths, numeric=()):
    arr = [headers, *rows]
    pars = [
        [p(str(value), ("cellhead" if i == 0 else "cell") + ("right" if j in numeric else ""))
         for j, value in enumerate(row)]
        for i, row in enumerate(arr)
    ]
    t = Table(pars, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BG, colors.white]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.65, LIGHT),
    ]))
    STORY.extend((t, Spacer(1, 7)))


def summarize(path, field):
    groups = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            groups[row[field]].append(row)
    return {name: tuple(mean(float(r[key]) for r in rows)
                        for key in ("accuracy", "roc_auc", "f1_flood"))
            for name, rows in groups.items()}


def format_scores(values):
    a, u, f = values
    return f"{a * 100:.2f}%", f"{u:.4f}", f"{f:.4f}"


class MatchedAUC(Flowable):
    def __init__(self, items):
        super().__init__()
        self.items = items
        self.width = WIDTH
        self.height = 118

    def draw(self):
        c = self.canv
        start, end, y_axis = 115, self.width-24, 40
        c.setFillColor(BG)
        c.roundRect(0, 0, self.width, self.height, 7, fill=1, stroke=0)

        def map_x(v):
            return start + (end-start)*(v-0.4)/0.6

        c.setFont("Helvetica", 8.5)
        c.setFillColor(SLATE)
        for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            x = map_x(v)
            c.setStrokeColor(SLATE if v == 0.5 else LIGHT)
            c.setDash([2, 3] if v == 0.5 else [])
            c.line(x, y_axis, x, 104)
            c.drawCentredString(x, y_axis-12, f"{v:.1f}")
        c.setDash([])
        for i, (name, source, local) in enumerate(self.items):
            y = 96 - i * 22
            c.setFillColor(NAVY)
            c.drawString(13, y-3, name)
            c.setStrokeColor(colors.HexColor("#A4BAC6"))
            c.line(map_x(source), y, map_x(local), y)
            c.setFillColor(NAVY)
            c.circle(map_x(source), y, 4, fill=1, stroke=0)
            c.setFillColor(TEAL)
            c.circle(map_x(local), y, 4, fill=1, stroke=0)
        c.setFillColor(NAVY)
        c.circle(17, 13, 3, fill=1, stroke=0)
        c.drawString(24, 10, "Trained in India")
        c.setFillColor(TEAL)
        c.circle(113, 13, 3, fill=1, stroke=0)
        c.drawString(120, 10, "Trained locally")
        c.setFillColor(SLATE)
        c.drawRightString(end, 10, "Pooled ROC-AUC on the same target rows")


def footer(c, doc):
    c.setStrokeColor(LIGHT)
    c.line(44, 42, A4[0]-44, 42)
    c.setFont("Helvetica", 8)
    c.setFillColor(SLATE)
    c.drawString(44, 27, "INDIAN FLOOD SUSCEPTIBILITY  /  EXTERNAL BENCHMARK")
    c.drawRightString(A4[0]-44, 27, f"10 Dec 2026   /   {doc.page}")


def build():
    global STORY
    STORY = []
    local_yangon = summarize(OUT / "yangon/yangon_fold_scores.csv", "model")
    two_yangon = summarize(ROOT.parent / "yangon_transfer/transfer_scores.csv", "evaluation")
    laos = summarize(ROOT / "laos_scores.csv", "test")
    korea = summarize(ROOT / "yeoju_scores.csv", "test")
    with (ROOT / "pooled_audit.csv").open() as f:
        pool = {r["test"]: r for r in csv.DictReader(f)}

    def fold_row(label, subset, result):
        return [label, subset, *format_scores(result)]

    def pooled_row(label, subset, key):
        r = pool[key]
        values = tuple(float(r[k]) for k in ("accuracy", "roc_auc", "f1_flood"))
        return fold_row(label, subset, values)

    def score_table(rows, first="Training and test data"):
        table([first, "Predictors", "Accuracy", "ROC-AUC", "Flood F1"], rows,
              [211, WIDTH-211-177, 59, 60, 58], (2, 3, 4))

    page("External benchmark / Eight-study review", "How well does the India flood model travel?", True)
    add("Aindrayan Mitra and Sagarika Chowdhury · Indian-Flood-Analysis", "small", 12)
    add("We evaluated the Extra Trees configuration on three published datasets and reviewed data access for five others. "
        "India-only transfer produced ROC-AUCs of <b>0.466</b> in Yangon, <b>0.703</b> in Nam Ngum and "
        "<b>0.787</b> in Yeoju. The Laos model detected 2 of 194 labeled flood points at the fixed 0.50 cutoff.")
    section("A   Train in India, test in another region")
    score_table([
        fold_row("India → Yangon · 250 points", "2 terrain", two_yangon["India to Yangon"]),
        fold_row("India → Nam Ngum · 388 points", "2 terrain", laos["India to Laos"]),
        fold_row("India → Yeoju · 308,154 cells", "Slope only", korea["India to Yeoju"]),
    ])
    add("Each fit used 32,000 points from four Indian events. The target region supplied no training rows or threshold tuning. "
        "Each row uses the full test sample in that region, with its published inventory labels.", "small")
    section("Same input features, different training data")
    plot_items = []
    for label, local in [("Yangon", "Yangon local CV"), ("Nam Ngum", "Laos 2 terrain random ET"),
                         ("Yeoju", "Yeoju 1 slope buffered ET")]:
        target = "Laos" if label == "Nam Ngum" else label
        plot_items.append((label, float(pool[f"India to {target}"]["roc_auc"]), float(pool[local]["roc_auc"])))
    STORY.append(MatchedAUC(plot_items))
    STORY.append(Spacer(1, 7))
    add("Figure 1. The two Extra Trees fits in each row use the same features and target rows. Local scores are pooled "
        "out-of-fold predictions. The dotted line marks chance ranking (0.50).", "small")
    add("The tests use one or two features from the original 21 because only those were aligned across the tested regions. "
        "Inventory definitions and sampling also differ by region. The scores measure performance on the released samples.", "small", 0)

    page("Nam Ngum River Basin / Laos", "Which of the 21 inputs match?")
    add("The authors released several versions of the point table. <b>Binary/flood5_1.csv</b> contains all 11 factors, "
        "388 distinct coordinates and 194 labeled points in each class. The table stores integers for reclassified predictors. "
        "The complete archive listing had no notebook or row-level holdout manifest. " +
        cite("Laos", "Paper") + " · " + link("Mendeley Data v1", "https://doi.org/10.17632/vhyykrs5pr.1"))
    table(["Your India inputs", "Laos fields and decision"], [
        ["<b>Elevation, slope</b> (2)", "Used for transfer after resampling meters and computing slope in degrees at the Laos points. The authors used ALOS-PALSAR-derived classes."],
        ["Curvature, TWI, river distance, NDVI (4)", "Related variables. Class codes, drainage or curvature definitions, and NDVI timing prevent a verified match."],
        ["Event rainfall metrics (4)", "Laos reports long-period rainfall. The event windows needed by the four India predictors are absent."],
        ["Clay and sand (2)", "The Laos soil-type categories do not supply clay and sand fractions."],
        ["WorldCover indicators (8)", "The Laos land-cover scheme has seven categories. No verified class crosswalk or event alignment was available."],
        ["HAND (1)", "No corresponding column. Laos aspect and stream power index have no India counterpart."],
    ], [169, WIDTH-169])
    add("<b>Directly compatible from the released CSV: 0/21. Reconstructed for transfer: 2/21.</b> "
        "Continuous values were recovered from five open 1-arc-second elevation tiles with a four-neighbor slope calculation. "
        "The archived Esri grids were missing the cell-data files required to read the authors’ continuous terrain. " +
        link("Tile source", "https://www.mapzen.com/blog/terrain-tile-service/"), "small")
    section("B   Train and test locally on all 11 Laos factors")
    score_table([
        fold_row("Extra Trees · randomized folds", "11 Laos", laos["Laos 11 factors random ET"]),
        fold_row("Random Forest · randomized folds", "11 Laos", laos["Laos 11 factors random RF"]),
        fold_row("Extra Trees · spatial blocks", "11 Laos", laos["Laos 11 factors spatial ET"]),
        fold_row("Random Forest · spatial blocks", "11 Laos", laos["Laos 11 factors spatial RF"]),
    ], "Model and split")
    add("The 5 randomized folds are stratified (seed 42). The 5 spatial folds hold out 20 km blocks without a boundary "
        "buffer. Both models share each split. RF is a fixed 400-tree baseline. The original Laos paper reports "
        "95.7% accuracy, 0.993 ROC-AUC and 0.962 F1 for its 70/30 RF test. Laos non-flood points were visually chosen "
        "and include hilltops and ridges, which can make the classes easier to distinguish. " + cite("Laos", "Paper"), "small")

    page("Local model comparisons", "Yangon, Yeoju and matched controls")
    section("B   Train and test locally on all published predictors")
    score_table([
        fold_row("Yangon · Extra Trees", "5 Yangon", local_yangon["Extra Trees (India M21 mapping settings)"]),
        fold_row("Yangon · Random Forest", "5 Yangon", local_yangon["Random Forest (Mone et al. settings)"]),
        fold_row("Yeoju · Extra Trees", "12 Yeoju", korea["Yeoju 12 factors buffered ET"]),
        fold_row("Yeoju · Random Forest", "12 Yeoju", korea["Yeoju 12 factors buffered RF"]),
    ], "Site and model")
    add("<b>Yangon.</b> Shuffled, stratified five-fold CV with Table S1 (183 flood, 67 non-flood). Mone et al. report RF "
        "80.4% accuracy, 0.846 ROC-AUC and 0.866 F1. " + cite("Yangon", "Paper") + " · " +
        link("Table S1", "https://ars.els-cdn.com/content/image/1-s2.0-S2950492926000131-mmc1.docx"), "small")
    add("<b>Yeoju.</b> First archived repeat (five folds of 6 km blocks and a 1,750 m buffer). The RF used 300 trees and "
        "the archived fold depths. Both fits used all buffered outer-training rows and fold median imputation. "
        "The authors’ RF used inner-training rows, other preprocessing and 5 repeats × 3 seeds. Their RF mean "
        "ROC-AUC was 0.915, with F1 0.854 at inner-selected thresholds. " + cite("Yeoju", "Paper") + " · " +
        link("Fold and feature archive", "https://doi.org/10.22747/paper_data.20261016.72"), "small")
    section("C   Train and test using only matched inputs")
    score_table([
        pooled_row("Yangon → Yangon · Extra Trees", "2 terrain", "Yangon local CV"),
        pooled_row("Laos → Laos · Extra Trees", "2 terrain", "Laos 2 terrain random ET"),
        pooled_row("Laos → Laos · Random Forest", "2 terrain", "Laos 2 terrain random RF"),
        pooled_row("Yeoju → Yeoju · Extra Trees", "Slope only", "Yeoju 1 slope buffered ET"),
        pooled_row("Yeoju → Yeoju · Random Forest", "Slope only", "Yeoju 1 slope buffered RF"),
        fold_row("India → held-out India event · ET", "2 terrain", laos["India event CV for Laos"]),
        fold_row("India → held-out India event · ET", "Slope only", korea["India event CV for Yeoju"]),
    ])
    add("Table B gives unweighted fold means. Table C gives pooled local results on the target inventory for direct "
        "comparison with Table A. The India controls give means over four event holdouts. India and Yangon used two "
        "continuous terrain fields. Yeoju transfers slope in degrees. TWI and land-use definitions lack a verified crosswalk. "
        "Elevation was absent from the authors’ 12-factor model. Yeoju’s 46 missing slopes were imputed from training rows.", "small")

    page("Data availability / Five further papers", "Which studies can be tested next?")
    table(["Study", "What is available", "What is missing for the same-data benchmark"], [
        [cite("England", "Dawson et al.") + "<br/>England", "Public flood outlines, feature layers, and grouped XGBoost, RF and CART scores.",
         "The sampled 15 m feature rows, seeds and fold identities. Rebuilding from the open layers would define a new benchmark."],
        [cite("Alappuzha", "Paitonpatrick & Dar") + "<br/>Alappuzha, India",
         "Open source imagery and layers. The paper lists a Zenodo code DOI and offers derived data on request.",
         "The labeled point matrix with dates, coordinates and folds. Kerala 2018 occurs in both studies, so shared pixels and dates must be checked before calling it an independent test."],
        [cite("Shebelle", "Saleh et al.") + "<br/>Shebelle, Somalia",
         "Published Extra Trees and stacking results. The authors offer the datasets and code on request.",
         "The labeled full feature table and test membership. The Extra Trees row is directly relevant once these are available."],
        [cite("Italy", "Saavedra Navarro & Manfreda") + "<br/>Italy",
         "References to satellite and archive layers and a 59-event holdout. Published RF test AUC is 0.795.",
         "The harmonized event inventory and the per-pixel test data, including temporally aligned rainfall."],
        [cite("Malda", "Halder et al.") + "<br/>Malda, India",
         "Published Sentinel-1 inventory methods and model scores.",
         "The labeled feature matrix and row-level partition. Verify independence from Indian 2020 event footprints before a transfer test."],
    ], [113, 158, WIDTH-271])
    add("No new accuracy, AUC or F1 estimates were produced for these five studies. The source papers and repositories above "
        "document the available inputs. Exact labels and partitions would make the same-data tests reproducible.", "small")
    section("What the experiments establish")
    add("On the Laos release, Random Forest was about 1.29 percentage points ahead of Extra Trees in mean accuracy "
        "on the same randomized folds. In Yeoju the local 12-factor Extra Trees had strong ranking (0.9168 AUC) and "
        "low F1 (0.4692) at the fixed cutoff. Those results support reporting the three metrics together. "
        "The full 21-feature model has yet to be evaluated on an external inventory with compatible predictors.")
    add("<b>Reproducibility.</b> India dataset snapshot 67410121a0fddc5ebab70061c880d30c61b2834b. "
        "M21 settings: 400 trees, sqrt feature subset, balanced classes, leaf size 1 and seed 42. "
        "Scikit-learn 1.8.0. Preprocessing was fitted on training rows. Threshold metrics use class 1 as the positive class "
        "and the model’s 0.50 decision boundary. The audit archive contains scripts, fold scores and checksums.", "small")
    doc = SimpleDocTemplate(str(OUT / "flood_external_benchmark.pdf"), pagesize=A4,
                            leftMargin=44, rightMargin=44, topMargin=40, bottomMargin=55,
                            title="Flood susceptibility external benchmark",
                            author="Aindrayan Mitra and Sagarika Chowdhury")
    doc.build(STORY, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build()
