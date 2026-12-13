# River predictor trial on the fixed 150,000-sample India dataset

The trial keeps the original training rows, event labels, India holdouts,
classifier settings, and external rosters. Two static predictors come
from the roughly 90 m MERIT Hydro grid. The first is the fraction of
valid terrain in a 1 km circular window with a height above nearest
drainage (HAND) of at most 5 m. The second is the natural log of one plus
the largest upstream drainage area in square kilometres in the same
window. The first describes how broadly low ground surrounds a
location. The second describes the size of the drainage entering a
nearby river or stream. Missing center-cell values are handled by the
standard numeric imputer fitted on each India training fold.

[MERIT Hydro data catalog](https://developers.google.com/earth-engine/datasets/catalog/MERIT_Hydro_v1_0_1)

The baseline uses the previous 15 predictors. The addition fit retains
all 15 and adds both predictors. The replacement fit swaps the 300 m
relative elevation and 1 km channel fraction for the two new predictors,
keeping 15 families. The earlier single-feature ablation motivated these
omissions. HAND, distance to river, slope, wetness, stream power, and the
other existing predictors keep their definitions. Only the feature set
changes across these fits.

Mean ROC-AUC on the fixed Assam, Bihar, and Kerala India holdouts ranks
the feature sets. The candidate cutoff maximizes mean holdout flood F1.
The larger cutoff breaks ties. A flood classification requires a score
strictly above the cutoff. Both original Assam years stay together,
with the same extra region exclusions as the frozen 150k baseline. The
two candidate models are refitted on all 150,000 India samples. The
chosen feature set, cutoffs, and model hashes are saved before external
evaluation.

The external tables report each fit at its India cutoff and all three
fits at the baseline's cutoff. They reuse the Laos, Yangon, Yeoju, and
Sylhet evaluation rosters. The baseline reproduces the previous
probabilities at every external point. The sites have been evaluated in
earlier experiments, so they are repeated retrospective benchmarks.
The training roster retains the older Barak Valley rows near Sylhet.

## Results

| Feature set | India mean ROC-AUC | India mean flood F1 | Locked cutoff |
| --- | ---: | ---: | ---: |
| Original 15 | 0.7825 | 0.7538 | 0.22 |
| Add both, 17 total | 0.7946 | 0.7635 | 0.24 |
| Swap two, 15 total | 0.7923 | 0.7612 | 0.25 |

| Site accuracy | Original 15 | Add both | Swap two |
| --- | ---: | ---: | ---: |
| Laos | 83.51% | 84.28% | 82.73% |
| Yangon | 67.20% | 65.20% | 64.40% |
| Yeoju | 83.67% | 84.01% | 82.28% |
| Sylhet | 63.81% | 64.60% | 64.57% |

The addition wins the India ranking. Laos ROC-AUC improves from 0.8899
to 0.8947 for this fit. It finds 135 of 194 floods with two false alarms,
compared with 131 and one for the baseline. It also reaches 84.28%
accuracy at the common 0.22 cutoff. In Yeoju, adding the two predictors
at the locked cutoff reduces false alarms from 46,995 to 23,977 and
reduces flood detections from 150,739 to 128,794. The mean site accuracy
at the separate cutoffs is 74.54% for the original 15, 74.52% for the
addition, and 73.49% for the swap. The experiment tests the two new
predictors as a pair.

## Reproduction

The earlier India inputs, frozen 150k baseline, and test rosters must be
available in the original workspace. The feature collection step uses
Earth Engine and the local Yeoju reproducibility archive. The sampled
tables and their receipts are packaged with the audit outputs.

```sh
python work/river_predictor_trial/sample_rivers.py india laos yangon yeoju sylhet
python work/river_predictor_trial/run_trial.py lock
python work/river_predictor_trial/run_trial.py score
python work/river_predictor_trial/verify_trial.py
```
