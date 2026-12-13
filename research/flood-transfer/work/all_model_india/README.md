# All 26 archived model families on the 15-predictor India benchmark

The comparison uses 32,000 rows and the same 15 predictor families as the
locked transfer study. The four test folds withhold Assam 2020, Assam 2022,
Bihar 2020 and Kerala 2018 in turn. Each held-out event has 4,000 flood and
4,000 non-flood labels. Assam shares many sampled locations across years.
The remaining two event holdouts also withhold separate regions.

## Comparison protocol

The five completed fits are read from work/five_model_india/results. Each was
selected from two candidate configurations by mean inner ROC-AUC. The 21
additional model families use one fixed configuration each. For all 26, the
cutoffs are selected by mean flood F1 on the other India events, and the
held-out event labels only score the final predictions. All models have a
second evaluation at a common 0.50 cutoff using exactly the same scores. The
leading rank is based on the unweighted mean of the four ROC-AUC scores, which
does not change when choosing a different binary cutoff.

Numeric imputation and land-cover and soil encoding fit only on the active
training partition. The repo's model-specific layers then fit as written.
The three graph models also receive coordinates to construct their neighbor
graphs, as in the original architecture. Their 15 environmental inputs
remain the same. A projected k-d tree implements the same local geographic
distance and pooling rules with limited memory. Tied neighbors can differ
from the original dense implementation.

## Settings and differences from the archived run

The additional classifiers are from the archived combined event leaderboard.
The fixed run uses the repository fast constructors with unchanged defaults
for the lighter models. It uses 400 CatBoost trees for standalone CatBoost,
125 member trees for the calibrated ensemble, no more than 2,500 boosting
rounds for the EBM, and five epochs each for the autoencoder and two
transformer variants. Repository fast settings use a reduced GA search,
2 CNN-BiLSTM epochs, 3 epochs for CNN-attention and the three graph models,
a 2-member MLP ensemble, and 5 TabNet epochs. They are CPU-friendly test
configurations. This ranks the evaluated settings. Architectural conclusions
depend on the configuration and search budget.

## Reproduction files

Run the preceding five-model benchmark and then run.py and combine.py in this
folder. Both scripts expect the sampled 15-predictor India tables and the
original processed India event CSV from the locked-transfer workspace. Use
scikit-learn 1.8.0 and the installed project model dependencies. The ZIP
contains the full 26-row rankings for both cutoff policies, all fold scores,
and out-of-fold predictions. The per-model filenames in the working folder
use the stable order declared in run.py.
