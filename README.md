# Flood Susceptibility Mapping Using Machine Learning

[Open the live Streamlit dashboard](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/)

The project began with a flood susceptibility study of four Indian events. The follow-up
study asked whether Extra Trees models trained on Indian floods could classify
flood and non-flood samples in other countries. The two released transfer
models, A and E, each use **150,000 India-only training rows**.

[Download Model A](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/india-flood-A-150k.joblib) ·
[Download Model E](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/india-flood-E-150k.joblib) ·
[Research code and results](research/flood-transfer/README.md) ·
[45 Indian training event groups](#45-indian-training-event-groups) ·
[India maps](#150k-a-and-e-susceptibility-maps) ·
[External maps](#a-and-e-susceptibility-maps-outside-india) ·
[GeoTIFF downloads](#download-the-external-geotiffs) ·
[All-site scorecard](#all-site-scorecard) ·
[Ten-study predictor comparison](#predictor-overlap-across-ten-external-studies) ·
[Study figures](#study-figures-and-diagnostics) ·
[Interactive dashboard](#interactive-dashboard) ·
[Original M21 maps](#8-susceptibility-maps)

## From four Indian floods to the 150k transfer models

### 1. Start with four Indian flood events

The original dataset had **32,000 rows**, with 8,000 each from Kerala 2018,
Assam 2020, Assam 2022, and Bihar 2020. It used Sentinel-1-derived flood labels
and the **21 predictors** used by M21, the original Extra Trees mapping model.

We compared 26 model configurations using spatial blocks and whole-event holdouts.
**H2 Soft-Voting** led the combined spatial leaderboard by mean ROC-AUC
(0.9125), and **M21 Extra Trees** led the combined event leaderboard (0.8673).
Those are different validation questions. Whole-event results motivated
taking Extra Trees into the transfer study. The repository also has separate
M21 summary files with slightly different scores, as documented in the
[manuscript audit](research/flood-transfer/outputs/flood_manuscript_review.pdf).
[Spatial leaderboard](outputs/final_evaluation/combined_block_leaderboard.csv) ·
[Event leaderboard](outputs/final_evaluation/combined_event_leaderboard.csv)

### 2. Test outside India and see where the model misses

An early test retrained Extra Trees on the two shared terrain predictors,
elevation and slope. The India-trained fit reached **38.00% in Yangon** and
**50.26% in Laos**. In Laos it caught just **2 of 194** flood points.
With 11 harmonized predictors and the same 0.50 cutoff, it reached **56.19%**
and caught **26 of 194**. Its ROC-AUC was already **0.8817**, revealing that
the scores ranked sites better than the 0.50 flood calls suggested.
[Yangon results](research/flood-transfer/work/yangon_transfer/transfer_scores.csv) ·
[Laos results](research/flood-transfer/work/laos_shared/results/laos_transfer_comparison.csv)

### 3. Harmonize predictors and choose cutoffs in India

We tested **2, 7, 11, and 15 predictor families**. The shared layers covered
terrain, drainage, vegetation, land cover, rainfall, and soil. The 15-family
set added height above drainage, 300 m relative elevation, 300 m local relief,
and the fraction of nearby cells containing a drainage channel.

A location is classified as flooded when its model score exceeds the cutoff.
We tested **91 cutoffs from 0.05 to 0.95** and picked them by mean flood F1
on Indian holdouts before scoring abroad. At its locked 0.26 cutoff, the
15-family fit reached **73.97% in Laos** and **81.26% in Yeoju**. The
11-family fit at its own locked 0.16 cutoff scored **79.90% in Laos** and
**60.36% in Yeoju**, so the effect of adding predictors varied by site. A separate **26-model rerun** on the common 15-family
inputs and the original 32,000 rows ranked H2 first by mean event ROC-AUC
(0.8597) and accuracy (77.78% with India-tuned cutoffs, 78.58% at 0.50).
Extra Trees scored 0.8488 ROC-AUC and remained the configuration used for A
and E. [Predictor and cutoff experiment](research/flood-transfer/work/locked_transfer/README.md) ·
[26-model rerun](research/flood-transfer/work/all_model_india/README.md)

### 4. Add more Indian flood events

We expanded the training set in stages using public flood maps and
Sentinel-1-based flood and dry samples from additional Indian basins. The
150k stage added **50,000 rows from 14 Indian flood events** to the 100k
cohort. In these expansion runs, Assam's two original years were held out
together. Bihar and Kerala were the other cutoff-selection regions.

| Indian training rows | Laos accuracy with 15 predictor families | Run |
| ---: | ---: | --- |
| 38,082 | 70.62% | [Three additional drainage areas](research/flood-transfer/work/india_basin_expansion/results/external_scores.csv) |
| 46,988 | 74.48% | [Additional river basins](research/flood-transfer/work/more_india_events/results/external_scores.csv) |
| 63,186 | 79.38% | [Third expansion](research/flood-transfer/work/india_events_round3/results/external_scores.csv) |
| 81,922 | 79.64% | [Fourth expansion](research/flood-transfer/work/india_events_round4/README.md) |
| 100,000 | 82.22% | [100k run](research/flood-transfer/work/india_events_100k/README.md) |
| 150,000 | 83.51% | [150k run](research/flood-transfer/work/india_events_150k/README.md) |

Each row uses its own India-selected cutoff. More rows helped Laos across
these expansion runs. In Yeoju, the 15-family **100k run reached 85.74%**,
and the corresponding 15-family **150k run reached 83.67%**.
[Expansion results](research/flood-transfer/work/india_events_150k/results/external_scores.csv)

#### 45 Indian training event groups

The 150k A and E roster contains the **4 original event groups plus 41
additional groups**, with **75,000 flood** and **75,000 dry** rows. An event
group is the combination of a sampled area and its flood label window. Each
group contributes equal numbers of flood and dry rows. The stage total
shows the cumulative training-set size when that group was first added.
Dates are the image dates or archive windows used to derive labels.

[Explore the 150k India study](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/india-150k-study) ·
[Download the event inventory](dashboard/data/india_training_events.csv)

<details>
<summary>View all 45 training event groups</summary>

| Stage total | Study area | Label date or archive window | Label source | Training rows |
| ---: | --- | --- | --- | ---: |
| 32,000 | Assam | 2020-06-30 – 2020-07-18 | Sentinel-1 | 8,000 |
| 32,000 | Assam | 2022-06-16 – 2022-06-28 | Sentinel-1 | 8,000 |
| 32,000 | Bihar | 2020-06-30 – 2020-07-18 | Sentinel-1 | 8,000 |
| 32,000 | Kerala | 2018-08-08 – 2018-08-22 | Sentinel-1 | 8,000 |
| 38,082 | Saurashtra coastal drainage | 2015-06-24 – 2015-06-29 | Global Flood Database (DFO 4265) | 1,644 |
| 38,082 | Chennai coastal drainage | 2015-11-10 – 2015-12-04 | Global Flood Database (DFO 4309) | 1,500 |
| 38,082 | Mahanadi delta | 2020-05-22 – 2020-05-30 | Sentinel-1 flood grid (Mondal et al.) | 2,938 |
| 46,988 | Krishna–Tungabhadra | 2009-09-25 – 2009-10-12 | Global Flood Database (DFO 3551) | 684 |
| 46,988 | Godavari | 2006-08-01 – 2006-09-10 | Global Flood Database (DFO 2940) | 2,210 |
| 46,988 | Tapi | 2006-07-28 – 2006-09-12 | Global Flood Database (DFO 2935) | 1,808 |
| 46,988 | Narmada | 2005-09-22 – 2005-10-11 | Global Flood Database (DFO 2734) | 1,170 |
| 46,988 | Brahmani–Baitarani drainage | 2007-09-22 – 2007-10-08 | Global Flood Database (DFO 3195) | 3,034 |
| 63,186 | Ghaggar floodplain | 2010-07-05 – 2010-07-15 | Global Flood Database (DFO 3674) | 4,000 |
| 63,186 | Damodar–Hooghly reach | 2017-07-27 – 2017-08-10 | Global Flood Database (DFO 4499) | 4,000 |
| 63,186 | Cauvery drainage | 2012-11-04 – 2012-11-08 | Global Flood Database (DFO 4001) | 3,334 |
| 63,186 | Manipur River valley | 2007-10-17 – 2007-10-24 | Global Flood Database (DFO 3208) | 1,036 |
| 63,186 | Sharda–upper Ghaghara | 2014-08-11 – 2014-09-08 | Global Flood Database (DFO 4171) | 3,828 |
| 81,922 | Sabarmati reach | 2007-07-01 – 2007-07-13 | Global Flood Database (DFO 3120) | 1,304 |
| 81,922 | Machchhu–Little Rann reach | 2007-08-08 – 2007-08-15 | Global Flood Database (DFO 3160) | 1,432 |
| 81,922 | Upper Yamuna reach | 2010-09-18 – 2010-09-30 | Global Flood Database (DFO 3717) | 4,000 |
| 81,922 | Barak Valley | 2022-05-23 | Sentinel-1 | 4,000 |
| 81,922 | Gomati–Tripura reach | 2024-08-21 | Sentinel-1 | 4,000 |
| 81,922 | Wainganga reach | 2022-07-19 | Sentinel-1 | 4,000 |
| 100,000 | Rapti–Balrampur | 2022-10-10 | Sentinel-1 | 2,272 |
| 100,000 | Upper Brahmaputra–Majuli | 2024-07-06 | Sentinel-1 | 2,272 |
| 100,000 | Subarnarekha–Balasore | 2024-09-22 | Sentinel-1 | 2,272 |
| 100,000 | Panchganga–Kolhapur | 2021-07-22 | Sentinel-1 | 2,174 |
| 100,000 | Lower Beas–Kapurthala | 2023-07-09 | Sentinel-1 | 2,272 |
| 100,000 | Budameru–Vijayawada | 2024-09-01 | Sentinel-1 | 2,272 |
| 100,000 | Middle Mahanadi–Sonepur | 2022-08-14 | Sentinel-1 | 2,272 |
| 100,000 | Ganga–Bhagalpur | 2024-09-22 | Sentinel-1 | 2,272 |
| 150,000 | Pennar–Nellore | 2025-11-01 | Sentinel-1 | 4,942 |
| 150,000 | Solani–Laksar | 2023-07-12 | Sentinel-1 | 4,944 |
| 150,000 | Ganga–Buxar | 2025-08-07 | Sentinel-1 | 4,944 |
| 150,000 | Ghataprabha–Mudhol | 2019-10-26 | Sentinel-1 | 1,762 |
| 150,000 | Teesta–Jalpaiguri | 2025-10-08 | Sentinel-1 | 1,848 |
| 150,000 | Lohit–Tinsukia | 2020-07-10 | Sentinel-1 | 4,944 |
| 150,000 | Lower Luni–Jalore | 2017-07-26 | Sentinel-1 | 4,944 |
| 150,000 | Chaliyar–Nilambur | 2019-08-10 | Sentinel-1 | 2,066 |
| 150,000 | Kosi–Ramnagar | 2021-10-21 | Sentinel-1 | 2,666 |
| 150,000 | Yamuna–Mathura | 2023-07-19 | Sentinel-1 | 4,944 |
| 150,000 | Bhagirathi–Murshidabad | 2000-09-18 – 2000-10-21 | Global Flood Database (DFO 1641) | 4,942 |
| 150,000 | Ganga–Varanasi | 2006-06-24 – 2006-08-03 | Global Flood Database (DFO 2894) | 1,288 |
| 150,000 | Lower Ganges east of Kolkata | 2007-07-03 – 2007-09-22 | Global Flood Database (DFO 3122) | 4,618 |
| 150,000 | Upper Brahmani–Rengali | 2008-09-22 – 2008-09-29 | Global Flood Database (DFO 3382) | 1,148 |

</details>

### 5. Build A and E on the same 150k rows

| Released model | Predictor families | India-selected cutoff | Predictor changes |
| --- | ---: | ---: | --- |
| **A** | 17 | 0.24 | Added the fraction of low ground within 1 km and the largest upstream drainage area within 1 km to the 15-family set. |
| **E** | 19 | 0.25 | Added stream order, runoff curve number, distance to permanent water, drainage density, and topsoil hydraulic conductivity to A. Removed long-term annual rainfall, aspect, and curvature. |

A uses two directional columns for its single aspect family. The
[model manifest](research/flood-transfer/models.json) lists the exact input columns,
cutoffs, and checkpoint hashes. On the 388-point Laos sample, A caught
**135 of 194** labeled floods with two false alarms. E caught **138 of 194**
with one false alarm. [River predictor experiment](research/flood-transfer/work/river_predictor_trial/README.md) ·
[Full A and E results](research/flood-transfer/outputs/india_150k_DEF_12_sites.csv)

### 6. Add, remove, and group predictors across ten external sites

We first screened 12 external sites. The common ten-site follow-ups covered
**Nam Ngum, Yangon, Yeoju, Sylhet, Lower Severn, Forlì, Semarang–Demak, Yom River,
São Paulo, and Busan**. Oman and Shebelle remained in the 12-site screen.
Bonn was added later as a separate external test. The [ten-study predictor audit](#predictor-overlap-across-ten-external-studies)
identified source-study inputs to consider alongside the layers already available in India.

We used the same 150,000 Indian rows for the predictor add/remove experiments
and chose cutoffs on Indian holdouts for each refit. Each external comparison
kept the test locations fixed for its site. The means below give each of the
ten sites equal weight.

| Experiment | Change | Mean accuracy across ten sites |
| --- | --- | --- |
| Baseline and first variants | A kept 17 families. B removed annual rainfall. C added stream order and runoff curve number to A. | A **71.40%**, B 71.53%, C 70.18%. [A–C results](research/flood-transfer/outputs/india_150k_ABC_12_sites.csv) |
| Grouped hydrology | D added five hydrology and soil layers. E removed annual rainfall, aspect, and curvature from D. F added a relative three-day rainfall extreme to E. | D 70.06%, E **70.70%**, F 69.64%. [D–F results](research/flood-transfer/outputs/india_150k_DEF_12_sites.csv) |
| One removal at a time | Dropped annual rainfall from D, then removed aspect or curvature in separate refits. | D without rainfall 70.22%, then without aspect 70.53% or without curvature 70.36%. [Rainfall removal](research/flood-transfer/outputs/india_150k_D_no_annual_rain_10_sites.csv) · [Aspect and curvature](research/flood-transfer/outputs/india_150k_aspect_curvature_10_sites.csv) |
| Single and paired additions | Added distance to permanent water, drainage density, and topsoil conductivity to A individually. Also tested distance to water and drainage density together. | Water 71.21%, drainage 71.02%, conductivity 70.70%, water and drainage 70.67%. [Single additions](research/flood-transfer/outputs/india_150k_A_single_additions_10_sites.csv) · [Paired addition](research/flood-transfer/outputs/india_150k_A_water_and_drainage_10_sites.csv) |
| India cutoff selection | Compared A's original cutoff with F1 and balanced-accuracy cutoffs from expanded Indian holdouts. | Original 71.40%, F1 70.50%, balanced accuracy 69.67%. [Cutoff results](research/flood-transfer/outputs/india_150k_expanded_cutoffs_10_sites.csv) |
| Urban flood labels | Kept E's predictors and 150,000-row training budget while testing more Indian urban flood points and verified replacement labels. | E 70.70%, urban E 70.42%, verified urban E 70.59%. [Urban label results](research/flood-transfer/outputs/india_150k_E_verified_urban_10_sites.csv) |

Predictor changes affected the sites differently. B gained 0.13 percentage
points over A in the ten-site mean. Pairing two additions to A gave a lower
mean than either single addition. We kept A and E as the released models to
show the transfer behavior of their two predictor sets.

### 7. Stress-test the four priority sites

Later comparisons focused on Laos, Yeoju, England, and São Paulo.
We tested [built-up fraction](research/flood-transfer/work/built_fraction/),
[recent rainfall](research/flood-transfer/work/recent_rainfall/),
[ponding](research/flood-transfer/outputs/india_150k_A_ponding_4_sites.csv),
and [additional urban flood examples](research/flood-transfer/outputs/india_150k_A_far_urban_4_sites.csv).
We also tested **eight Extra Trees settings** using four leaf sizes and two
split-feature settings. The tuned candidate reached 86.75% in England and
83.25% in Laos. An **852-rule** India-only search for when E should override
an A dry call recovered zero additional Laos floods on the external test.
[Tree tuning](research/flood-transfer/outputs/india_150k_A_tuned_4_sites.csv) ·
[Second-opinion trial](research/flood-transfer/work/india_ae_second_opinion/india_rule_lock.json)

A final expansion tested both models on **200,000 Indian rows**. We added
40,000 Laos-like and 10,000 Yeoju-like rows from matched Indian flood and
nearby dry locations. A fell to **83.76% in Laos**. E stayed at **85.31% in
Laos** and rose from **82.45% to 83.91% in Yeoju**. Of the four 150k and
200k fits in this experiment, original A retained the highest mean accuracy.
[200k comparison](research/flood-transfer/outputs/india_200k_terrain_A_E_four_sites.csv) ·
[Added events and sample counts](research/flood-transfer/work/india_200k_terrain/selected_supplement_events.csv)

## A vs E vs published benchmarks

All three models were trained in India and evaluated on the same test
locations within each site. This table uses the India-locked cutoffs.

| Test site | Model A · 150k | Model E · 150k | Extra Trees 100k | Published benchmark |
| --- | ---: | ---: | ---: | --- |
| Nam Ngum, Laos | 84.28% | **85.31%** | 82.22% | 95.70% · Random Forest, [Mangkhaseum et al.](https://doi.org/10.1080/19475705.2024.2357650) |
| Yeoju, South Korea | 84.01% | 82.45% | **85.74%** | 84.93% · Random Forest mean balanced accuracy, [Han et al. reproducibility archive](https://data.kigam.re.kr/data/PA-132) |
| Lower Severn, England | **86.17%** | 84.58% | 80.08% | 80.00% · XGBoost, [Dawson et al., Table 2](https://onlinelibrary.wiley.com/doi/full/10.1002/ail2.88#ail288-tbl-0002) |
| São Paulo, Brazil | **78.14%** | 77.05% | 73.22% | 72.48% · Random Forest, [Alcântara et al.](https://link.springer.com/article/10.1007/s44288-025-00362-9) |

**A averaged 83.15% across the four sites.** The England paper evaluated a country-scale dataset, while our
sample comes from the Lower Severn. Our São Paulo sample uses one dated flood
and local controls. The papers use different samples or validation designs,
and we returned to several external sites during tuning.
[Accuracy, ROC-AUC, F1, floods caught, and false alarms](research/flood-transfer/outputs/india_150k_DEF_12_sites.csv)

## All-site scorecard

**Extra Trees 100k** is the archived model trained on 100,000 Indian rows
with 15 predictor families and an India-selected cutoff of 0.26. Its original
archive covered Laos, Yeoju, Yangon, and Sylhet. We refit the same 100,000 rows
with the archived Extra Trees settings, then scored the other nine sites on
the same test locations as A and E. The refit reproduced every probability
within (10^{-12}) and every flood call on the four archived sites. Its
serialized checkpoint has a different file hash.

| Test site | Model A · 150k | Model E · 150k | Extra Trees 100k | Published result |
| --- | ---: | ---: | ---: | --- |
| Nam Ngum, Laos | 84.28% | 85.31% | 82.22% | 95.70% accuracy, [Random Forest](https://doi.org/10.1080/19475705.2024.2357650) |
| Yeoju, South Korea | 84.01% | 82.45% | 85.74% | 84.93% balanced accuracy, [Random Forest archive](https://data.kigam.re.kr/data/PA-132) |
| Lower Severn, England | 86.17% | 84.58% | 80.08% | 80.00% accuracy, [XGBoost](https://onlinelibrary.wiley.com/doi/full/10.1002/ail2.88#ail288-tbl-0002) |
| São Paulo, Brazil | 78.14% | 77.05% | 73.22% | 72.48% accuracy, [Random Forest](https://link.springer.com/article/10.1007/s44288-025-00362-9) |
| Yangon, Myanmar | 65.20% | 64.80% | 64.80% | 80.40% accuracy, [Random Forest](https://www.sciencedirect.com/science/article/pii/S2950492926000131) |
| Sylhet, Bangladesh | 64.60% | 68.05% | 64.65% | 88.39% mean spatial-block accuracy, [XGBoost archive](https://doi.org/10.5281/zenodo.23334392) |
| Forlì, Italy | 65.00% | 65.75% | 63.75% | 0.812 ROC-AUC, [ANN](https://isprs-archives.copernicus.org/articles/L-M-1-2026/477/2026/isprs-archives-L-M-1-2026-477-2026.pdf#page=4) |
| Semarang–Demak, Indonesia | 63.00% | 65.33% | 62.33% | 79.10% accuracy, [Random Forest](https://journal.unnes.ac.id/journals/smds/article/view/62500) |
| Busan, South Korea | 67.00% | 58.58% | 74.83% | 0.835 ROC-AUC, [XGBoost](https://www.mdpi.com/2073-4441/18/21/2715) |
| Yom River, Thailand | 56.58% | 55.08% | 58.00% | 89.60% verification accuracy, [Random Forest](https://www.tandfonline.com/doi/pdf/10.1080/10106049.2025.2461531#page=16) |
| Al Mudhaibi, Oman | 51.22% | 51.22% | 50.00% | 83.00% Oman test accuracy, [AdaBoost](https://www.mdpi.com/2673-7418/6/4/78) |
| Shebelle, Somalia | 52.08% | 53.25% | 49.33% | 91.26% accuracy, [Stacking ensemble](https://doi.org/10.1080/10106049.2026.2756764) |
| Bonn, Germany | 83.92% | 83.33% | 77.17% | [Copernicus flood delineation](https://mapping.emergency.copernicus.eu/activations/EMSR517/) |

Both website scorecards show a green dot and list the models whose selected
accuracy exceeds the source figure. The figure may come from a different
sample or validation protocol. In Yeoju, the balanced test roster makes our
accuracy equal to our balanced accuracy. The dot compares against the authors’
Random Forest. Their GAT reached 89.78% mean balanced accuracy. Forlì and
Busan list ROC-AUC as context. Bonn’s Copernicus source supplies the flood map.
[Benchmark metrics and evaluation protocols](dashboard/data/external_benchmarks.csv)

[Interactive scorecard](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?panel=all-sites) ·
[12-site A/E scores](research/flood-transfer/outputs/india_150k_DEF_12_sites.csv) ·
[Original 100k scores](research/flood-transfer/work/india_events_100k/results/external_scores.csv) ·
[Additional 100k site scores](research/flood-transfer/outputs/extra_trees_100k_additional_sites.csv) ·
[100k refit and scoring script](dashboard/prepare_scorecard_100k.py) ·
[Bonn scores](research/flood-transfer/outputs/bonn_2021/results.csv)

### Best accuracy on the test sample

Both scorecards offer **Best on test sample** alongside **India-locked**.
The sweep uses saved scores from the same trained models and evaluates the
cutoffs at every distinct score and both endpoints. For tied maxima it
keeps the India-locked cutoff if it reaches the maximum, or uses the
highest evaluated cutoff otherwise. Use **Score cutoff** in the metric
menu to see the chosen values. Open **Cutoff curves** below either scorecard
and move **Shared cutoff** to compare accuracy, flood F1, floods caught, and
false alarms for all three models at one threshold. The slider includes
0.01 increments and each model’s exact locked and best cutoffs for that site.

The sweep covers **all 13 sites for each of the three models**. A led at six
sites, E at five, and Extra Trees 100k at two. A sweep result describes the
labeled sample used to choose the cutoff. Use the India-locked figures when
reporting transfer at thresholds chosen in India.

| Site | Highest test-sample accuracy of the three models | Model | Score cutoff |
| --- | ---: | --- | ---: |
| Nam Ngum | 89.95% | E | 0.045 |
| Yeoju | 85.82% | Extra Trees 100k | 0.27 |
| Lower Severn | 86.92% | A | 0.32 |
| São Paulo | 78.69% | A | 0.23 |
| Yangon | 74.00% | Extra Trees 100k | 0.0175 |
| Sylhet | 79.65% | A | 0.66625 |
| Forlì | 68.83% | E | 0.385 |
| Semarang–Demak | 76.58% | A | 0.66375 |
| Busan | 78.92% | A | 0.07 |
| Yom River | 73.58% | E | 0.5725 |
| Al Mudhaibi | 85.37% | E | 0.53375 |
| Shebelle | 61.33% | E | 0.5575 |
| Bonn | 84.50% | A | 0.215 |

#### Where our scores exceeded the listed study figure

| Site | Study benchmark | Highest India-locked score | Highest test-sample score |
| --- | --- | --- | --- |
| Yeoju | Random Forest, 84.93% mean balanced accuracy | Extra Trees 100k, **85.74%** at **0.26** | Extra Trees 100k, **85.82%** at **0.27** |
| Lower Severn | England-wide XGBoost, 80.00% accuracy | A, **86.17%** at **0.24** | A, **86.92%** at **0.32** |
| São Paulo | Random Forest, 72.48% accuracy | A, **78.14%** at **0.24** | A, **78.69%** at **0.23** |
| Al Mudhaibi | AdaBoost, 83.00% Oman test accuracy | A and E, 51.22% at 0.24 and 0.25 | E, **85.37%** at **0.53375** |

The Yeoju comparison uses Random Forest. The same authors reported **89.78%**
mean balanced accuracy for GAT. Oman's higher value comes from choosing E's
cutoff using the 82 labeled Oman test points. Each row compares scores across
the evaluation protocols documented in the [benchmark sources](dashboard/data/external_benchmarks.csv).

![Accuracy gains in percentage points from test-sample cutoffs across 13 sites](outputs/figures/external_cutoff_accuracy_gains.png)

![Test accuracy curves with India-locked and best test-sample cutoffs for four priority sites](outputs/figures/external_cutoff_accuracy_curves.png)

[Interactive cutoff curves](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?panel=all-sites&cutoff=test_best) ·
[All cutoffs and metrics](research/flood-transfer/outputs/external_best_accuracy_cutoffs.csv) ·
[Sweep reproduction](dashboard/prepare_scorecard_cutoffs.py) · [Figure reproduction](dashboard/prepare_external_cutoff_figures.py)

## 150k A and E susceptibility maps

The released Extra Trees checkpoints were run across the **Assam, Bihar, and
Kerala study areas** on a common **3 arc-second grid** (about 90 m).
A uses its original 17 predictor families and E its original 19, with
feature order and preprocessing from the saved pipelines. The Assam 2020
and 2022 study areas share the same bounds, so each model has one Assam
panel. The years identify the original study areas. The maps use historical
predictor layers and show relative susceptibility across those areas.

![Flood susceptibility scores from A and E across Assam, Bihar, and Kerala](outputs/figures/ae_susceptibility_india.png)

Both rows use the same 0–1 color scale. Gray marks persistent water in the
1984–1999 reference layer or cells missing terrain coverage. Predictor
layers retain their original source detail, so a 90 m output cell can contain
values from coarser inputs. The saved pipelines fill gaps in individual
predictors where terrain coverage is available. Read the scores as relative
susceptibility across each map.

![Where A and E exceed their India-selected cutoffs across Assam, Bihar, and Kerala](outputs/figures/ae_cutoff_agreement_india.png)

The agreement map applies the locked India cutoffs **above 0.24 for A** and
**above 0.25 for E**. It shows where the two models make the same or
different calls. Map coverage overlaps the India training regions. The
external point tests above provide the transfer evaluation.

The raster run checked checkpoint hashes and feature columns, compared
raster cells with direct predictor samples, and verified equal grids and
valid-pixel masks for A and E. E's stream-order layer uses the nearest
[HydroRIVERS v1.0](https://www.hydrosheds.org/products/hydrorivers) reach
with the same local UTM distance rule as the point experiments.
[Map generator](research/flood-transfer/map_ae.py) ·
[Raster validation record](research/flood-transfer/outputs/ae_map_validation.json)

<details>
<summary>Reproduce the A and E maps</summary>

Place the release checkpoints at the paths in the [model manifest](research/flood-transfer/models.json).
Install [the transfer dependencies](research/flood-transfer/requirements.txt)
plus `earthengine-api`, `geopandas`, `matplotlib`, `pyarrow`, `pyogrio`,
`pyproj`, and `rasterio`. Use an authenticated Earth Engine session, an
Earth Engine project you can access, and the HydroRIVERS Asia shapefile ZIP.

```bash
python research/flood-transfer/map_ae.py \
  --project "$FLOOD_GEE_PROJECT" \
  --hydrorivers /path/to/HydroRIVERS_v10_as_shp.zip \
  --output /path/to/ae_maps
```

The output folder contains the six score GeoTIFFs, both figures, and the
validation record. Keep the cached predictor tiles if you need to re-render
without querying Earth Engine again.

</details>

## A and E susceptibility maps outside India

The original 150k India-trained **Model A (17 predictor families)** and
**Model E (19)** were applied to five external benchmark areas. Both
models use the same **3 arc-second grid** within each area and the same
mask for persistent water and missing terrain coverage. The map windows
cover the archived Nam Ngum benchmark points, the Yeoju inventory grid,
the Lower Severn and São Paulo study areas, and the Al Mudhaibi study window
in Oman (57.85–58.45° E, 22.32–22.83° N).
[Nam Ngum inventory](https://data.mendeley.com/datasets/vhyykrs5pr/1) ·
[Yeoju archive](https://data.kigam.re.kr/data/PA-132) ·
[England and São Paulo point tests](#a-vs-e-vs-published-benchmarks)

![A and E susceptibility scores for Nam Ngum, Yeoju, the Lower Severn, and São Paulo](outputs/figures/ae_susceptibility_external.png)

The scores share a 0–1 scale. They show relative susceptibility across
each window using historical predictor layers. Model accuracy comes from
the original labeled samples within the windows.
[Four-site benchmark table](#a-vs-e-vs-published-benchmarks)

![Agreement between A and E at their locked India cutoffs across the four external sites](outputs/figures/ae_cutoff_agreement_external.png)

The agreement figures apply the original India-selected cutoffs. A flags
cells **above 0.24** and E flags cells **above 0.25**. E uses the nearest
HydroRIVERS reach. Oman uses the same Asia, Africa, and Europe and Middle East
archives that were used for its point benchmark.
[External raster validation and map bounds](research/flood-transfer/outputs/ae_external_map_validation.json)

### Download the external GeoTIFFs

Each GeoTIFF contains one continuous susceptibility score raster on the
EPSG:4326 map grid. For a cutoff map, use scores above 0.24 for A and
above 0.25 for E. The detailed views below pair both score maps with
their cutoff agreement map.

| Study area | Model A GeoTIFF | Model E GeoTIFF | Detailed maps |
| --- | --- | --- | --- |
| Nam Ngum, Laos | [Download A](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/laos_model_a.tif) | [Download E](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/laos_model_e.tif) | [Open figure](outputs/figures/ae_external_laos.png) |
| Yeoju, South Korea | [Download A](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/yeoju_model_a.tif) | [Download E](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/yeoju_model_e.tif) | [Open figure](outputs/figures/ae_external_yeoju.png) |
| Lower Severn, England | [Download A](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/england_model_a.tif) | [Download E](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/england_model_e.tif) | [Open figure](outputs/figures/ae_external_england.png) |
| São Paulo, Brazil | [Download A](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/sao_paulo_model_a.tif) | [Download E](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/sao_paulo_model_e.tif) | [Open figure](outputs/figures/ae_external_sao_paulo.png) |
| Al Mudhaibi, Oman | [Download A](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/oman_model_a.tif) | [Download E](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/oman_model_e.tif) | [Open figure](outputs/figures/ae_external_oman.png) |

[GitHub release with the checkpoints and GeoTIFFs](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/tag/flood-transfer-models-v1)

<details>
<summary>View detailed susceptibility and agreement maps for all five sites</summary>

![Nam Ngum, Laos susceptibility scores and locked-cutoff agreement for Models A and E](outputs/figures/ae_external_laos.png)

![Yeoju, South Korea susceptibility scores and locked-cutoff agreement for Models A and E](outputs/figures/ae_external_yeoju.png)

![Lower Severn, England susceptibility scores and locked-cutoff agreement for Models A and E](outputs/figures/ae_external_england.png)

![São Paulo, Brazil susceptibility scores and locked-cutoff agreement for Models A and E](outputs/figures/ae_external_sao_paulo.png)

![Al Mudhaibi, Oman susceptibility scores and locked-cutoff agreement for Models A and E](outputs/figures/ae_external_oman.png)

</details>

<details>
<summary>Reproduce the four external maps</summary>

Use the same Python and Earth Engine setup as the India maps. Supply the
[HydroRIVERS](https://www.hydrosheds.org/products/hydrorivers) regional
shapefile ZIPs and the original release checkpoints.

```bash
python research/flood-transfer/map_ae.py \
  --regions laos yeoju england sao_paulo \
  --project "$FLOOD_GEE_PROJECT" \
  --hydrorivers /path/to/HydroRIVERS_v10_as_shp.zip \
  --hydrorivers-europe /path/to/HydroRIVERS_v10_eu_shp.zip \
  --hydrorivers-south-america /path/to/HydroRIVERS_v10_sa_shp.zip \
  --output /path/to/ae_external_maps
```

</details>

For Oman, use `--regions oman` and add `--hydrorivers-africa` with the Africa
shapefile ZIP alongside the Asia and Europe and Middle East ZIPs. The Oman
rasters cover the April 2024 study window on a **720 × 612** grid. The point
validation reproduced both checkpoints’ archived scores and flood calls at
all **82** Sentinel-1 test locations from 19 April. [Oman swipe map](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=oman&map=A%2FE%20swipe)

### Comparing India-locked and test-sample cutoff maps

In **Compare sites → Study area → Compare cutoffs**, the left map applies
the original India-selected cutoffs. The right map applies the cutoffs that
maximized accuracy on the site's labeled test sample. Each coverage percentage
uses every grid cell with scores from both models. The A and E totals each
include the cells flagged by both models.

For **A / 100k** or **E / 100k**, turn on **Include Extra Trees 100k** and
choose a **Map pair**. The 100k model uses its India-locked **0.26** cutoff
on the left and its own best test-sample cutoff on the right. The table
reports the share flagged by each selected model and by both.
[Open Yeoju with A and 100k](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=yeoju&map=Compare%20cutoffs&pair=a-100k)

Turn on **Show what changed** and select A, E, or Extra Trees 100k. The map
highlights cells that were newly flagged or no longer flagged when moving
from the India-locked cutoff to the best test-sample cutoff. The counts and
percentages use the full mapped grid. **Copy this view** saves the site and
model selection. [Open the 100k change map for Oman](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=oman&map=Compare%20cutoffs&change=100k)

**Download comparison summary CSV** exports the selected site and pair at
both cutoff settings, with full-grid coverage and metrics from the labeled
test sample. The CSV keeps those two denominators in separate columns.

| Study area | Cutoff setting | Cutoff A / E | Mapped cells | A flags | E flags | Both flag |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Yeoju, South Korea](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=yeoju&map=Compare%20cutoffs) | India-locked | 0.24 / 0.25 | 160,409 | 16.51% | 14.84% | 13.73% |
| Yeoju | Best on test sample | 0.175 / 0.165 | 160,409 | 20.86% | 21.12% | 18.83% |
| [Lower Severn, England](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=england&map=Compare%20cutoffs) | India-locked | 0.24 / 0.25 | 394,505 | 20.68% | 22.28% | 17.87% |
| Lower Severn | Best on test sample | 0.32 / 0.2875 | 394,505 | 13.67% | 18.58% | 12.55% |
| [São Paulo, Brazil](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=sao_paulo&map=Compare%20cutoffs) | India-locked | 0.24 / 0.25 | 386,400 | 13.94% | 11.58% | 9.44% |
| São Paulo | Best on test sample | 0.23 / 0.1825 | 386,400 | 14.92% | 18.77% | 12.79% |
| [Al Mudhaibi, Oman](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=oman&map=Compare%20cutoffs) | India-locked | 0.24 / 0.25 | 440,640 | 99.77% | 97.13% | 97.12% |
| Al Mudhaibi | Best on test sample | 0.72 / 0.53375 | 440,640 | 38.68% | 35.00% | 32.52% |

<details>
<summary>View the four side-by-side cutoff figures</summary>

![Yeoju agreement at India-locked and test-sample cutoffs](outputs/figures/ae_cutoff_comparison_yeoju.png)

![Lower Severn agreement at India-locked and test-sample cutoffs](outputs/figures/ae_cutoff_comparison_england.png)

![São Paulo agreement at India-locked and test-sample cutoffs](outputs/figures/ae_cutoff_comparison_sao_paulo.png)

![Al Mudhaibi agreement at India-locked and test-sample cutoffs](outputs/figures/ae_cutoff_comparison_oman.png)

</details>

<details>
<summary>Reproduce the coverage table and figures from the released GeoTIFFs</summary>

Place the A and E GeoTIFFs for the four sites in one directory. Run from the
repository root with the research dependencies installed.

```bash
python dashboard/prepare_data.py --rasters /path/to/rasters --sites yeoju england sao_paulo oman
python research/flood-transfer/plot_ae_figures.py --rasters /path/to/rasters \
  --output outputs/figures --cutoff-comparisons dashboard/data
```

To generate the 100k pair counts too, add `--baseline-rasters /path/to/100k-rasters`
to the `prepare_data.py` command.

</details>

### Extra Trees 100k susceptibility maps

Extra Trees 100k uses **100,000 Indian training rows**, **15 predictor families**,
and a **0.26 India-locked cutoff**. A uses all 15 of those families and adds
two. E shares 12 and uses seven other families. In **Predictors → Explore
model inputs**, turn on **Include Extra Trees 100k** to compare the inputs.

Turn on **Include Extra Trees 100k** in **Study area** and pick **A / 100k**
or **E / 100k** to compare scores, swipe the aligned maps, or see which
cells each model flags at its India-locked cutoff. The archived 100k refit
reproduced the saved test scores and cutoff decisions at all four sites.
The new GeoTIFFs use the same grid and mask as A and E.
[Open a 100k comparison](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=yeoju&map=Scores&pair=a-100k)

| Study area | Grid flagged by A / E / 100k | Extra Trees 100k map |
| --- | --- | --- |
| Yeoju, South Korea | 16.51% / 14.84% / 24.40% | [Figure](outputs/figures/extra_trees_100k_yeoju.png) · [GeoTIFF](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/yeoju_model_100k.tif) |
| Lower Severn, England | 20.68% / 22.28% / 26.47% | [Figure](outputs/figures/extra_trees_100k_england.png) · [GeoTIFF](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/england_model_100k.tif) |
| São Paulo, Brazil | 13.94% / 11.58% / 16.87% | [Figure](outputs/figures/extra_trees_100k_sao_paulo.png) · [GeoTIFF](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/sao_paulo_model_100k.tif) |
| Al Mudhaibi, Oman | 99.77% / 97.13% / 99.92% | [Figure](outputs/figures/extra_trees_100k_oman.png) · [GeoTIFF](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/download/flood-transfer-models-v1/oman_model_100k.tif) |

![Percentage of each mapped grid flagged by A, E, and Extra Trees 100k at India-locked cutoffs](outputs/figures/extra_trees_100k_grid_coverage.png)

[Map validation and checksums](research/flood-transfer/outputs/extra_trees_100k_map_validation.json) ·
[Map generator](dashboard/prepare_baseline_maps.py) ·
[Figure generator](research/flood-transfer/plot_ae_figures.py)

## Predictor overlap across ten external studies

The ten retained comparison studies used **45 distinct predictor concepts**
under this audit’s grouping. The released models use **22 concepts** between
them, **16** of which also appear in the studies. That leaves **29
study concepts outside both models** and **51 distinct concepts** across
the studies and the two releases together.

| Site and source | Study inputs | In A | In E | In either | Outside both |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Nam Ngum, Laos](https://doi.org/10.1080/19475705.2024.2357650) | 11 | 10 | 7 | 10 | 1 |
| [Yeoju, South Korea](https://doi.org/10.1080/19475705.2026.2764487) | 12 | 3 | 3 | 3 | 9 |
| [Lower Severn, England](https://onlinelibrary.wiley.com/doi/full/10.1002/ail2.88) | 9 | 3 | 3 | 4 | 5 |
| [São Paulo, Brazil](https://link.springer.com/article/10.1007/s44288-025-00362-9/tables/1) | 15 | 6 | 8 | 8 | 7 |
| [Yangon, Myanmar](https://doi.org/10.1016/j.susgeo.2026.100025) | 5 | 4 | 4 | 4 | 1 |
| [Sylhet, Bangladesh](https://doi.org/10.5281/zenodo.23334392) | 11 | 9 | 8 | 10 | 1 |
| [Forlì, Italy](https://doi.org/10.5194/isprs-archives-L-M-1-2026-477-2026) | 5 | 3 | 3 | 3 | 2 |
| [Semarang–Demak, Indonesia](https://doi.org/10.15294/smds.v1i1.62500) | 15 | 8 | 8 | 9 | 6 |
| [Busan, South Korea](https://doi.org/10.3390/w18212715) | 11 | 8 | 6 | 8 | 3 |
| [Yom River, Thailand](https://doi.org/10.1080/10106049.2025.2461531) | 13 | 10 | 8 | 11 | 2 |

“In either” counts a concept once if it appears in A, E, or both.
Matching concepts can use different source layers, formulas, or spatial
scales. One-hot land cover and aspect encodings each count as one family.
Rainfall averages, historical rainfall extremes, and each event or
antecedent accumulation window are counted separately. The inventory
covers the ten sites kept after the Oman and Somalia screen and compares
published inputs with the two released models.
[Input names and source notes](dashboard/data/external_predictor_audit.json) ·
[Explore the comparison](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/predictors-and-cutoffs)

## Study figures and diagnostics

### Training data coverage

The released A and E models share a training roster of **150,000 rows
across 45 Indian flood-event groups**, with 75,000 flood and 75,000 dry
reference labels. The map shows where samples were taken, and the line
tracks the expansion from the original four events.

![Indian training sample locations and growth from 32,000 to 150,000 rows](outputs/figures/ae_india_training_coverage.png)

### External model performance and errors

Accuracy and flood F1 use the locked cutoffs. ROC-AUC measures how well
the scores rank flood points ahead of dry points across possible cutoffs.

![Accuracy, ROC-AUC, and flood F1 for A and E on the four external test samples](outputs/figures/ae_external_benchmark_metrics.png)

Missed floods are shown as a share of labeled floods, and false alarms
as a share of labeled dry points. Each marker also gives the underlying
count and sample total.

![Missed floods and false alarms for A and E, shown as rates and counts](outputs/figures/ae_external_error_rates.png)

[Source scores and counts](research/flood-transfer/outputs/india_150k_DEF_12_sites.csv) ·
[Figure generator](research/flood-transfer/plot_ae_figures.py)

<details>
<summary>São Paulo point errors and the archived A/E blend experiment</summary>

This exploratory map locates the missed floods and false alarms for the
original A and E checkpoints and a trial blend on the labeled São Paulo
sample. The trial blend has its own India-selected settings.
[Blend experiment settings](research/flood-transfer/work/india_ae_blend/india_blend_lock.json)

![São Paulo point classification errors for A, E, and the trial blend](research/flood-transfer/outputs/figures/sao_paulo_model_errors.png)

</details>

### Released-model predictors and cutoffs

The five India validation folds cover **45 event groups**. The importance
figure measures the average ROC-AUC loss after each predictor family is
shuffled. The cutoff figure shows the event-weighted trade-off between
flood recall and false alarms, with the deployed cutoffs marked at
**0.24 for A** and **0.25 for E**.

![Held-out permutation importance for the released A and E models](research/flood-transfer/outputs/figures/ae_150k_predictor_importance.png)

![Flood F1, recall, and false alarm rate at different cutoffs on 45 Indian event groups](research/flood-transfer/outputs/figures/ae_india_45_event_cutoff_curves.png)

[Predictor trial scores](research/flood-transfer/outputs/figures/india_predictor_trial_scores.png) ·
[Ten-study overlap figure](research/flood-transfer/outputs/figures/external_predictor_overlap.png) ·
[Figure generator](research/flood-transfer/plot_predictor_cutoff_figures.py)

### Additional transfer test in Bonn, Germany

We scored the released India-trained models at their locked cutoffs on
1,200 cells from the 15 July 2021 flood near Bonn. The reference sample
contains 600 Copernicus-mapped flood cells and 600 nearby radar-stable dry
cells. These scores characterize the balanced Bonn sample.
[Copernicus EMSR517](https://mapping.emergency.copernicus.eu/activations/EMSR517/)

| Model | Cutoff | Accuracy | ROC-AUC | Flood F1 | Floods caught | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.24 | 83.92% | 0.9087 | 0.8412 | 511 / 600 | 104 / 600 |
| E | 0.25 | 83.33% | 0.9003 | 0.8358 | 509 / 600 | 109 / 600 |

[Bonn comparison figure](research/flood-transfer/outputs/figures/ae_bonn_2021_benchmark.png) ·
[Results CSV](research/flood-transfer/outputs/bonn_2021/results.csv) ·
[Sampling and extraction record](research/flood-transfer/outputs/bonn_2021/protocol.json)

### Original four-event diagnostics

The archive below follows the earlier India dataset and evaluation runs.
Feature importance refers to M21, the 21-predictor Extra Trees model.

<details>
<summary>View original sample locations, held-out event performance, and feature importance</summary>

![Locations of the original India samples by radar-derived reference label](outputs/figures/17_sample_location_reference_labels.png)

![ROC-AUC by held-out Indian event and model](outputs/figures/06_event_auc_heatmap.png)

![M21 Extra Trees feature importance under spatial and event validation](outputs/figures/m21_feature_importance_comparison.png)

</details>

| What to explore | Archived figures |
| --- | --- |
| Samples and method | [Reference-label balance](outputs/figures/16_dataset_class_balance.png) · [Dataset by event](outputs/figures/18_event_dataset_profile.png) · [Validation design](outputs/figures/19_evaluation_protocol.png) |
| Model comparison | [Held-out event leaderboard](outputs/figures/01_event_auc_leaderboard.png) · [Spatial vs event AUC](outputs/figures/02_spatial_vs_event_auc.png) · [Metrics heatmap](outputs/figures/03_model_metrics_heatmap.png) · [Finalist scorecard](outputs/figures/20_finalist_scorecard.png) |
| Generalization by event | [Finalists by event](outputs/figures/07_finalists_by_event.png) · [Event AUC variability](outputs/figures/08_event_auc_variability.png) · [Generalization gap](outputs/figures/09_generalization_gap.png) · [Finalist event profiles](outputs/figures/10_finalist_event_profiles.png) |
| Classification and cutoff | [Confusion matrices](outputs/figures/11_event_confusion_matrices.png) · [ROC curves](outputs/figures/12_event_roc_curves.png) · [Precision–recall curves](outputs/figures/13_event_precision_recall_curves.png) · [Threshold sensitivity](outputs/figures/14_threshold_sensitivity.png) · [Calibration](outputs/figures/15_event_calibration.png) |

## Interactive dashboard

[Open the dashboard in your browser](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/)

Use the **☀ / ☾** switch under the sidebar page links for Light and Dark mode.
The top-right **⋮** menu also offers System mode.

To run it locally, install the dashboard dependencies and run Streamlit from the project root.

```bash
python -m pip install -r requirements_streamlit.txt
python -m streamlit run app.py
```

- **Compare sites** opens A and E score maps, cutoff agreement, evaluation
  metrics, and GeoTIFF downloads for Yeoju, Lower Severn, São Paulo, and
  Al Mudhaibi. The Nam Ngum results are in **All-site scorecard**, and its maps
  are in **Research figures** and the GitHub release.
  **Show test errors** in Oman uses the 82 Sentinel-1 test locations.
  **Compare cutoffs** shows both cutoff settings side by side for each
  selectable study area, with full-grid coverage for each model in the
  selected pair and their overlap.
  **Benchmark highlights**
  compares Yeoju, Lower Severn, São Paulo, and Oman with the published accuracy
  figures. **All-site
  scorecard** shows the saved results for all 13 sites. The cutoff policy
  carries across both scorecards and **Study area**. Select **Best on test
  sample** to see the site-selected thresholds, associated accuracy changes,
  agreement map, and test errors. Click a row in **Benchmark highlights** to
  open its map, then select **Benchmark highlights** to return to the same settings.
  **Copy this view** restores the cutoff policy with the scorecard metric or
  the selected site, map, and test-error filters.
  In **Swipe**, drag the divider and click a cell to see
  both susceptibility scores and whether each exceeds the selected cutoff.
  Use **Include Extra Trees 100k** and **Map pair** for the optional 100k
  comparison and its GeoTIFFs at the India-locked cutoffs.
  The interactive score maps use sampled previews from the validated rasters.
  **Show test errors** supports A / E, A / 100k, and E / 100k under either
  cutoff policy. Filter to missed floods, false alarms, or errors made by
  one or both models in the selected pair. Click a point to see the reference
  label and both predictions. **Download CSV** exports the matching points.
  Turn on **Show cutoff changes** and pick A, E, or 100k to see which labeled
  test points switched predictions between the two cutoffs. The table compares
  floods recovered, newly missed floods, false alarms added or removed, and
  accuracy and flood F1 changes for all three models at the selected site.
  It flags models whose accuracy rises while flood F1 falls.
  Open **Flood recall vs. false-alarm rate** to see how A, E, and 100k move
  across the cutoff sweep. Circles mark the India-locked cutoffs and diamonds
  mark the cutoffs that maximize accuracy on the labeled test sample.
  Use **Max false-alarm rate** to find each model’s highest recall within the
  limit on that sample. Squares mark those cutoffs. Ties use the highest
  evaluated cutoff.
  **Download all-site limit CSV** exports the same limit, cutoffs, recall,
  and actual false-alarm rates for all three models across the four sites.
  **Download all-site cutoff changes CSV** exports the counts, cutoffs,
  labeled sample sizes, accuracy, and flood F1 for all four study areas.
  Changes are best test cutoff minus India-locked, in percentage points
  for accuracy and on the 0–1 scale for flood F1.
  Pick a **Change type** and use **Download CSV** to export matching points
  with coordinates, reference labels, and predictions at both cutoffs.
  [Open the São Paulo 100k test point changes](https://indian-flood-analysis-v4mxe287izqy7b98dcgxmm.streamlit.app/?site=sao_paulo&map=Show%20test%20errors&error_change=100k)
- **Model selection** ranks all 26 models from each saved evaluation run.
  Open **Model index** for the configuration codes, ranking labels, and a
  description of each model. M21 is Extra Trees, and H2 (M07) is the
  soft-voting hybrid of Random Forest, XGBoost, and a multilayer perceptron.
  Change the protocol, metric, or number of models shown to see how rankings
  change. Pick any two models to compare the selected metric across the four
  held-out Indian floods. The comparison uses the selected event run or the
  original event scores alongside spatial-block rankings.
- **Predictors** compares A and E with held-out permutation importance and
  lists their shared and model-specific inputs, with optional 100k overlap.
  Open the ten-study comparison
  to inspect the published inputs and see which ones overlap. The trial explorer filters
  saved predictor combinations and shows how accuracy, ROC-AUC and flood F1
  changed on the selected evaluation set.
- **Cutoffs** compares trial and locked confusion matrices across all 45
  Indian event groups or any one event. Five folds hold out whole events,
  keep the Assam years together, and exclude nearby training points within
  30 km. The original Assam, Bihar and Kerala cutoff-selection run is also
  available. Open **External cutoff curves** and turn on **Show Extra Trees
  100k** to add its scores and cutoff markers to the four external plots.
  [Fold assignments](dashboard/data/india_event_validation.json)
- **Research figures** groups the saved maps and charts into thumbnail
  galleries. Select a figure to enlarge it, read a short guide, or download
  the available PNG or PDF. Use the arrows or the left and right arrow keys
  to browse the current section. Zoom in and drag the figure to read small
  labels. Use **Fit** to return to the whole figure.
- **Original India study** covers the original 32,000 rows from four events
  and the earlier validation views.
- **150k India study** lists the 45 event groups with dates, label sources,
  and sample counts. The sidebar slider jumps to any of the seven training
  stages and shows how many event groups, flood samples, and dry samples
  were added. Use **Through stage** for cumulative coverage or **Added at
  stage** for the new events. The on-page filters apply to the full-width
  map, table, and CSV. Orange pins show additions at the current stage,
  gray pins show earlier events, and purple marks the focused event.
  **Play expansion** steps through the stages automatically.

The dashboard uses the tracked evaluation data and previews. The cutoff
slider uses India holdout predictions and leaves the released A and E
cutoffs fixed. [Map preview and original cutoff generator](dashboard/prepare_data.py) ·
[45-event validation and importance generator](dashboard/prepare_event_validation.py)

## Original M21 mapping workflow

### 1. Project Overview

This project develops a machine-learning pipeline for mapping flood
susceptibility across four historical flood events in India:

- Kerala, 2018
- Assam, 2020
- Assam, 2022
- Bihar, 2020

The pipeline integrates remotely sensed information, terrain characteristics,
rainfall, vegetation, hydrological variables, soil properties, and land cover.

The principal model configuration, M21, uses 21 predictor features and an
Extra Trees classifier to generate pixel-level flood susceptibility maps.

The project includes spatial block cross-validation, event-held-out
evaluation, model comparisons, sensitivity analysis, feature importance,
raster validation, and a Streamlit dashboard.

### 2. Project Status

Completed:
- Four-event dataset construction and preprocessing
- Construction of a 21-predictor feature set
- Extra Trees model training
- Spatial block cross-validation
- Event-held-out cross-validation
- Susceptibility raster generation
- Feature importance and permutation importance analysis
- Threshold, hyperparameter, and predictor sensitivity analysis
- Raster consistency checks
- Research figure generation
- Streamlit dashboard

Pending for the original M21 mapping workflow:
- Independent validation of the four original susceptibility maps
- Fair re-evaluation of competing models using identical corrected data
  and validation splits
- Final model selection after the fair comparison

### 3. Dataset and Labels

The processed dataset is located at:

`data/processed/flood_dataset.csv`

It contains approximately 32,000 sampled observations and 21 predictor
features, alongside event identifiers, labels, and other metadata.

The binary target is named `flooded`.

#### Important label limitation

The target is derived from Sentinel-1 radar backscatter changes and is a
weak label, not independently verified flood ground truth.

Consequently, model performance measures agreement with the constructed
labels. They do not, by themselves, establish equivalent accuracy against
observed flood extent.

The sampled dataset is approximately balanced between the two classes.
Metrics such as precision therefore should not be interpreted as estimates
of precision under the actual prevalence of flooding in the landscape.

ESA WorldCover 2021 is used in the processing workflow. Because the study
includes historical events, the temporal mismatch between this land-cover
product and the event dates is a limitation.

### 4. Predictor Variables

The M21 model uses 21 predictors spanning the following categories:

- Land cover
- Terrain
- Rainfall
- Vegetation
- Hydrology
- Soil properties

The predictor rasters are stored in:

`data/raw/predictor_rasters/`

The raster workflow uses a nominal 90 m grid. Coordinate reference systems
are event-specific projected coordinate systems.

See `config.py` and the processing scripts for the precise predictor
definitions and event configurations.

### 5. Model

The final M21 model is an Extra Trees classifier.

Model artifact:

`outputs/models/m21_extra_trees.joblib`

The model uses 400 trees, square-root feature subsampling, balanced class
weights, a fixed random seed, and median imputation within the model
pipeline.

The model artifact and associated metadata should be treated as the
reproducible outputs of the current training run.

### 6. Validation Methodology

#### Spatial block cross-validation

Spatial block cross-validation evaluates the model using geographically
separated groups of observations. This reduces the optimistic estimates
that can arise when neighbouring pixels appear in both training and
validation sets.

Current M21 results:

| Metric | Mean |
|---|---:|
| ROC-AUC | 0.9072 |
| F1 score | 0.8350 |
| Intersection over Union | 0.7168 |
| Accuracy | 0.8244 |

#### Event-held-out cross-validation

Event-held-out evaluation tests transfer to a flood event excluded from
training. It is a more demanding test of generalization across events,
although results can vary substantially with event characteristics.

Current M21 results:

| Metric | Mean |
|---|---:|
| ROC-AUC | 0.8656 |
| F1 score | 0.8182 |
| Intersection over Union | 0.7013 |
| Accuracy | 0.8053 |

The four event-held-out ROC-AUC values range from approximately 0.7033
to 0.9630. This variation indicates that performance is not uniform
across events.

These results are internal evaluations against the constructed labels.
Independent validation remains necessary.

### 7. Interpretability and Sensitivity Analysis

The project includes:

- Predictor and grouped-feature importance
- Permutation importance
- Importance-ranking stability across validation schemes
- Classification threshold sensitivity
- Hyperparameter sensitivity
- Sensitivity to removing land-cover predictors

Land-cover predictors are among the most influential features in the
current model. Removing land-cover information reduces internal
cross-validation performance.

Feature importance describes model reliance, not necessarily causal
relationships with flooding.

### 8. Susceptibility Maps

These archived maps use **M21 Extra Trees, 21 predictors, and the original
32,000 rows from four Indian events**. The [150k transfer-model maps](#150k-a-and-e-susceptibility-maps)
use the released A and E checkpoints.

![M21 susceptibility maps for the four original Indian events](outputs/figures/m21_susceptibility_all_events.png)

The original susceptibility GeoTIFFs are stored in

`outputs/susceptibility/`

The expected event outputs are:

- `m21_susceptibility_assam_2020.tif`
- `m21_susceptibility_assam_2022.tif`
- `m21_susceptibility_bihar_2020.tif`
- `m21_susceptibility_kerala_2018.tif`

The raster values represent model-estimated susceptibility scores
between 0 and 1 for valid prediction pixels. They should not be interpreted
as calibrated real-world flood probabilities unless calibration has
been independently established.

The plotting script is:

`06_plot_susceptibility_maps.py`

Raster validation is performed by:

`08_validate_rasters.py`
