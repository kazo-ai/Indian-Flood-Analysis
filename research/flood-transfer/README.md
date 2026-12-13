# India-only flood model transfer experiments

This folder records the experiments that tested models trained on Indian flood data in other regions. The original A and E checkpoints each use 150,000 Indian training rows. A uses 17 predictor families and a cutoff of 0.24. E uses 19 predictor families and a cutoff of 0.25. Both cutoffs were selected on Indian holdouts.

| Files | Contents |
| --- | --- |
| [outputs](outputs/) | Comparison tables and audit reports, including the 150k A/E and 200k terrain experiments |
| [outputs/figures](outputs/figures/) | Study maps, accuracy figures, and the São Paulo error map |
| [outputs/main.tex](outputs/main.tex) and [outputs/references.bib](outputs/references.bib) | IEEE manuscript and BibTeX references |
| [work](work/) | Archived experiment code, settings, and evaluation records |
| [models.json](models.json) | Exact predictor names and order, thresholds, file paths, and checksums |

## Verify the saved A and E benchmark

Run from this directory in an environment with the packages listed in requirements.txt.

```bash
python -m pip install -r requirements.txt
python verify_models.py
```

The script checks the model and feature table files and reproduces accuracy, ROC-AUC, F1, and confusion counts for Laos, Yeoju, England, and São Paulo. The local predictor tables were exported with the experiment's original feature definitions. They include an India training snapshot with the original holdout masks. The 200k comparison records the earlier experiment whose 200k checkpoints were removed after evaluation.

The archived scripts retain the original directory layout. Some earlier analyses require their public source archives or additional sampled layers from the Codex workspace. The relative work/repo link gives those scripts access to the enclosing project's original files.

## Store the model binaries

The project keeps the two model files and predictor tables locally. The Git ignore rules exclude model binaries, the local training and test tables, and compact point-level archives. Download the two checkpoints from the [India-only A and E release](https://github.com/kazo-ai/Indian-Flood-Analysis/releases/tag/flood-transfer-models-v1). Save them at the paths below, relative to this directory. The SHA-256 checksums are in [models.json](models.json).

| Release file | Local path |
| --- | --- |
| india-flood-A-150k.joblib | work/river_predictor_trial/results/add.joblib |
| india-flood-E-150k.joblib | work/india_def_150k/results/E.joblib |
