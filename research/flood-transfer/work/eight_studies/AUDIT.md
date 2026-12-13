# External flood benchmark
10 December 2026

## Source data

- India. Indian-Flood-Analysis commit 67410121a0fddc5ebab70061c880d30c61b2834b, data/processed/flood_dataset.csv. The four events are Assam 2020 and 2022, Bihar 2020, and Kerala 2018.
  https://github.com/kazo-ai/Indian-Flood-Analysis/tree/67410121a0fddc5ebab70061c880d30c61b2834b
- Laos. Mangkhaseum et al., DOI 10.1080/19475705.2024.2357650. Mendeley Data v1, DOI 10.17632/vhyykrs5pr.1. The outer archive contains Binary Data.zip with Binary/flood5_1.csv. The analyzed 11-factor Lao table contains 388 distinct coordinates and balanced inventory labels. The analysis excludes coordinates from model features.
  https://data.mendeley.com/datasets/vhyykrs5pr/1
- Laos terrain. Mapzen open 1-arc-second Skadi tiles. Paths follow https://s3.amazonaws.com/elevation-tiles-prod/skadi/{latitude}/{tile}.hgt.gz where latitude is the first three characters of the tile filename. We extract elevation and four neighbors at the closest cell after interpreting the point coordinates as UTM zone 48N (the raster archive projection). Slope uses geodesic spacing between opposing neighbors.
  https://www.mapzen.com/blog/terrain-tile-service/
- Yeoju. Han et al., DOI 10.1080/19475705.2026.2764487. The reproducibility archive provides the repeat-0 feature matrix, test identities and labels in graph sensitivity records, and Random Forest run metadata. Test records cover each row once and match the grid labels and RF record counts. We recovered the outer-buffer masks by applying the 1,750 m rule and checking the archived training counts. RF reuses fold depths with seed 42. Both new models use all buffered outer-training rows, numeric category codes and median imputation. The source study uses five repeats and three seeds, inner-training fitting and a different preprocessing and threshold protocol.
  https://data.kigam.re.kr/data/PA-132
  https://data.kigam.re.kr/data/PA-117
- Yangon. Mone et al., DOI 10.1016/j.susgeo.2026.100025. See the Yangon scripts and supplement notes.
  https://ars.els-cdn.com/content/image/1-s2.0-S2950492926000131-mmc1.docx

## Read the results

- laos_scores.csv and yeoju_scores.csv contain test-fold counts and metrics. The India to region row is a single pooled test with an India-only fit on the shared input columns. Its by target fold rows give the same predictions split by target fold.
- pooled_audit.csv provides pooled local and transfer scores and confusion counts, independently checked from prediction records. The report uses unweighted fold means for local full-predictor results and India event controls, and pooled scores for matched inputs on identical test rows.
- The Laos spatial check and randomized benchmark use fresh splits (seed 42). The Laos RF comparator has 400 trees and sqrt feature sampling. The published Laos RF used a 70/30 holdout. The release supplies no verified holdout row map or exact RF settings. Both local splits one-hot encode nominal aspect, curvature, land use and soil, and preserve the other ordinal codes.
- A flood score greater than 0.50 gives class 1 and exact ties go to class 0. No threshold was fitted to external labels. The sampled positive rates reflect the evaluation design.
- The Yangon folders contain the earlier fold and transfer tables, Table S1 CSV, predictions and scripts.

## Reproduce

Use Python 3.14 with scikit-learn 1.8.0, NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1 and pyproj 3.8.0. Extract the work and outputs folders into the workspace root. Restore the Indian CSV at work/repo/data/processed/flood_dataset.csv. Extract the outer Laos archive under work/eight_studies/laos and put the five tiles in work/eight_studies/laos_terrain. Put Yeoju_reproducibility.zip in Downloads. Check the files against SHA256SUMS.txt. Run these commands from the workspace root.

    python work/eight_studies/benchmark.py laos
    python work/eight_studies/benchmark.py yeoju
    python work/eight_studies/verify.py
    python work/eight_studies/report.py

The report requires ReportLab. The bundled prediction and score files allow numerical checks without retraining. The original data providers host the large source archives.
