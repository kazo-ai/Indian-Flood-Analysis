# India-trained H2 and Extra Trees external benchmark

Both models use the 15 predictor families from the earlier India benchmark.
H2 averages the flood probabilities from Random Forest, XGBoost, and a
standardized MLP. Extra Trees uses 400 trees. The candidate H2 weights
were 1:1:1 and 2:2:1 in that order. The candidate Extra Trees minimum
leaf sizes were 1 and 10.

For each candidate, train on three India events and predict the fourth.
Choose settings by the highest mean event ROC-AUC, and choose one cutoff
per model by the highest mean flood F1 on those India predictions. The
cutoff grid runs from 0.05 through 0.95 in steps of 0.01. Candidate order
breaks an exact AUC tie and the larger cutoff breaks an F1 tie. A model
calls flood when its score is strictly above its cutoff.

Preprocessing is fitted inside each India training partition. After
selection, each model is refitted with its chosen setting on all 32,000
India rows. Both model files and their cutoffs are registered in a
checksum manifest before the external scoring command opens external
data. The India fold scores in this folder were used for selection.
The two Assam events share sampled locations.

The external sites use the same samples as the earlier Extra Trees
comparison. Positive and negative counts are 194 and 194 for Nam Ngum
(Laos), 183 and 67 for Yangon (Myanmar), 154,077 and 154,077 for Yeoju
(South Korea), and 10,000 and 10,000 for Sylhet (Bangladesh). The sites
differ in class balance, cell or point sampling, and flood label
definitions. The results describe susceptibility classification on
these retrospective samples.

## Files and reproduction

- `results/external_scores.csv` contains both models' metrics and confusion counts.
- `results/locked_models.json` records the features, settings, cutoffs, and hashes.
- `results/india_*.csv*` contain the India model and cutoff selection evidence.
- `results/*_predictions.csv.gz` contain the point-level scores for both models.
- `results/h2.joblib` and `results/extra_trees.joblib` are the frozen pipelines
  in the workspace, with India-fitted preprocessing included.

Run the commands below in the original project workspace with the
previous benchmark artifacts and sampled tables present. The Yeoju
label verifier reads the published `Yeoju_reproducibility.zip` from
Downloads. No feature extraction or network access is needed when using
the sampled tables. Use the dependency versions listed in the lock.

```sh
python work/h2_external/run.py lock
python work/h2_external/run.py score
```
