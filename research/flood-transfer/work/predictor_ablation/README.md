# Five leave-one-predictor-out tests for India-only flood transfer

Each ablation removes one of the five predictor families added relative to the
original 21-column India benchmark. Removing aspect removes its two directional
components together. The other omissions are stream power index, relative
elevation in 300 m, local relief in 300 m and channel fraction within 1 km. HAND
stays in all five drop-one sets because it was an original India predictor.

## Model selection and evaluation

All five variants have 14 predictor families. The model uses 400 Extra Trees
with random state 42, balanced class weights and square-root feature sampling.
For each variant with minimum leaf size 1 or 10, models are trained on three of
the four Indian events and predict the fourth. The primary score for tuning is
unweighted mean flood F1 across the four validation events. The cutoff search
uses 0.05 to 0.95 in steps of 0.01, and a score strictly above the cutoff is
called flooded. All tuning and preprocessing use India data only. The original
15-predictor model and the earlier 11-predictor model have already undergone
that India-only selection and are included as unchanged reference runs.

The configurations and data hashes are saved to locked_ablation.json before any
external scoring. Each tuned variant is then trained on all 32,000 Indian
points, and scored on the same test vectors as the prior experiment. Laos has
388 labeled points, Yangon has 250, and Yeoju has 308,154 sampled grid cells.
Each site counts once in the cross-site mean. The ranking uses mean accuracy,
then mean ROC-AUC and mean F1. Pooling rows would let Yeoju dominate. The
same-cutoff diagnostic applies the full model's 0.26 cutoff to the ablated
probabilities. It does not override the locked test cutoffs.

The full and ablated models can use related terrain variables as substitutes.
An omission measures the performance change when refitting the model. Input transforms are fixed across sites. These public
benchmarks have been explored before and have different sampling schemes. Some
historical predictor layers postdate the recorded flooding in Yeoju. Evidence
from these tests describes retrospective susceptibility. A feature collection
chosen using the three external scores requires evaluation at a fresh site
for an independent claim about transfer.

## Findings

The full 15-family model had 74.01% mean external accuracy with the three
regions weighted equally. Dropping local relief was the closest ablation at
73.95% using its India-selected cutoff of 0.29. At the original 0.26 cutoff,
that same ablation had 74.47% mean accuracy. It improved accuracy in Laos and
Yeoju and lowered it in Yangon. The full 15 and the local-relief omission are
sensible candidates for a new independent test. Dropping relative elevation had
the highest mean ROC-AUC (0.7715). Dropping relative elevation or channel density
raised AUC on all three samples. Dropping aspect or stream power lowered mean
accuracy, ROC-AUC, and F1 relative to the full 15-family fit.

## Outputs

- external_scores.csv: all seven fits, with accuracy, AUC, F1, balanced accuracy,
  cutoff and confusion counts per region.
- change_vs_full_15.csv: the differences for each omission, with positive values
  favoring the omission.
- equal_region_summary.csv: equal-weight regional means and worst-site accuracy.
- external_at_full_model_cutoff.csv: sensitivity at the unchanged full-model cutoff.
- india_tuning_scores.csv and india_event_scores.csv: model selection results.
- *_predictions.csv.gz and india_holdout_predictions.csv.gz: probability records.
- locked_ablation.json: input hashes, parameters, feature lists and India fold scores.

Use the sampled feature and label files from the previous locked-transfer run.
From the same workspace, with scikit-learn 1.8.0, run:

    python work/predictor_ablation/ablate.py choose
    python work/predictor_ablation/ablate.py compare
    python work/predictor_ablation/verify.py

The earlier locked-transfer bundle and its README document the feature layers,
India source CSV and three study data releases. Yeoju labels are recovered from
the public archived first repeat in Yeoju_reproducibility.zip.
