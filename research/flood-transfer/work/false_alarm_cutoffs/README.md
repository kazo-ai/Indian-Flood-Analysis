# India-only cutoff selection to reduce false alarms

The two India-trained Extra Trees fits and their continuous predictions are
from the earlier locked-transfer, ablation and Sylhet experiments. The new
comparison changes only the score cutoffs. Training and preprocessing remain
as fitted. A flood call requires a score strictly above the cutoff.

## Selection rule

Evaluate cutoffs from the original value through 0.95 in 0.01 steps.
Keep candidates that preserve at least 90% of the old true-positive count
in each of the four Indian event holdouts. Minimize the total India
holdout false alarms. Break ties by retaining more true positives,
then choosing the lower cutoff. The recall retention requirement applies
to India alone. A held-out Indian event means a whole historical event
was excluded from the fit that generated its scores.

The 15-predictor cutoff moved from 0.26 to 0.33 and India false alarms
fell from 5,860 to 5,090. The 14-predictor cutoff moved from 0.29 to 0.36
and India false alarms fell from 5,410 to 4,686. These are the holdouts
used to choose the cutoffs. The external predictions were read after
selection and were used only for evaluation in this experiment.
ROC-AUC uses the same continuous scores and is unchanged by the cutoff.

## Files and reproduction

The CSVs contain old and new counts and metrics for all four India
holdouts and four external samples. The locked threshold manifest records
the selection rule, thresholds, India score prerequisites and their hashes.
The previous benchmark outputs contain the scores needed to reproduce
this cutoff comparison. From the original workspace with pandas, scipy
and scikit-learn installed, run:

    python work/false_alarm_cutoffs/cutoffs.py choose
    python work/false_alarm_cutoffs/cutoffs.py evaluate

External results describe the existing samples in Nam Ngum, Yangon, Yeoju
and Sylhet. Flood labels, sample class proportions and spatial support
differ between datasets. The first three samples have already been used
in prior evaluations, as has the Sylhet sample.
