# Five-model India event holdout benchmark on 15 predictors

The benchmark uses the same 32,000 sampled Indian points and the same 15
predictor families as the locked external-transfer run. The four outer tests
each hold out one whole event (Assam 2020, Assam 2022, Bihar 2020, Kerala 2018).
Each has 4,000 flood and 4,000 non-flood labels. Both Assam events share many
sampled locations. This measures event transfer with overlap in the Assam
folds, and the Bihar and Kerala folds hold out separate geographic regions.
The labels are retrospective radar-derived inundation labels.

## Model comparison

- Extra Trees: 400 trees, balanced class weights and square-root feature
  subsampling. Minimum leaf size candidates are 1 and 10.
- Random Forest: 300 trees and square-root feature subsampling. Minimum
  leaf size candidates are 2 and 10.
- XGBoost: 400 trees, learning rate 0.05, row and column subsampling 0.8,
  and tree depth 3 or 6.
- H2 soft voting: a probability average of the project RF, XGBoost and
  64/32-unit MLP. The candidate weights in that order are 1:1:1 and 2:2:1.
  RF and XGBoost members use the project defaults, leaf size 2 and tree depth
  6 respectively. The MLP uses early stopping inside the fitting portion.
- Logistic regression: regularization parameter C of 0.1 or 1.

Two parameter configurations per model were tested. For each outer fold, the
other three events are rotated as inner holdouts. The model parameter with
highest mean inner ROC-AUC is selected. The selected candidate's score cutoff
is chosen by mean inner flood F1 on the 0.05–0.95 grid in 0.01 increments.
Configuration order breaks exact AUC ties. A larger cutoff breaks exact F1 ties.
After selection the model refits on the three available events and the fourth
is evaluated once. The same 0.50 cutoff is reported as an additional reference
using those same scores. A score above the cutoff is a flood call.

Training-only preprocessing includes median imputation for numeric data,
one-hot encoding for land cover and soil categories, and standardization for
logistic regression and the MLP. All models use random seed 42. Accuracy,
ROC-AUC and flood-class F1 in the summary are means across the four events.
Floods caught and false alarms are totals across the outer holdouts. Each
has 16,000 opportunities across all four events. Pooled F1 can differ from
mean fold F1.

## Results and reproduction

- five_model_summary.csv reports both operating policies.
- event_scores.csv reports the four folds and their confusion counts.
- inner_selection.csv gives candidate AUCs and the chosen parameter and cutoff.
- holdout_predictions.csv.gz contains each point's held-out score.

Run benchmark.py from the existing workspace with the sampled India tables
under work/laos_shared/sampled and work/locked_transfer/sampled. The same
source files and reference preprocessing are used as in the earlier
locked-transfer comparison. Versions used were Python 3.14, scikit-learn
1.8.0, XGBoost 3.4.1, and NumPy 2.5.4.
