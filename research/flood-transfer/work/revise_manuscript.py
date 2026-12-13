from pathlib import Path

path = Path("outputs/main.tex")
paper = path.read_text()
def replace(old, new):
    global paper
    if paper.count(old) != 1:
        raise ValueError(old[:120])
    paper = paper.replace(old, new)

replace(
    "The experiment illustrates how the choice of held-out unit affects the evidence available for selecting a model for historical flood susceptibility mapping.",
    "Against logistic regression, the archived Extra Trees gains are concentrated in the two Assam holdouts, which share many sampled locations across years. This distinction matters when choosing a model for a repeat event in a familiar area or an event in an unsampled region.",
)
replace(
    "We examine these two forms of generalization using the Indian Flood Analysis repository",
    "A team choosing a model for retrospective flood mapping needs to know whether gains measured on held-out locations persist when the model is applied to a different event. We examine this model-selection problem using the Indian Flood Analysis repository",
)
replace(
    r"within three states (Table~\ref{tab:events}).",
    r"within three states (Fig.~\ref{fig:study_windows} and Table~\ref{tab:events}).",
)
replace(
    r"JRC Global Surface Water occurrence below 50\%",
    r"JRC Global Surface Water v1.4 occurrence below 50\% \cite{jrc_v14}",
)
replace(
    "Eligible pixels that fail the positive rule receive a negative label.\n\n",
    r"""Eligible pixels that fail the positive rule receive a negative label.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/study_windows.pdf}
\caption{Configured rectangular study windows. The Assam 2020 and 2022 events use the same footprint. Land outline from Natural Earth, 1:50 million.}
\label{fig:study_windows}
\end{figure}

""",
)
replace(
    "The archived CNN-BiLSTM (H4) and TabNet (M24) entries were run using reduced configurations.",
    "The archived CNN-BiLSTM (H4) and TabNet (M24) entries are explicitly marked as reduced configurations. The main runner also offers fast and full settings that change training budgets for several models, including M21.",
)
replace(
    "Adjacent cells can fall on opposite sides of the spatial split. In event holdout the two Assam years can lie on opposite sides over the same footprint.",
    (
        "Adjacent cells can fall on opposite sides of the spatial split. "
        "In the checked-in dataset, the two Assam years share all 40 occupied spatial cells and 5,823 of their 8,000 sampled coordinate pairs per year (72.8\\%). "
        "Each Assam holdout therefore contains many locations also sampled in a training year. "
        "The Bihar and Kerala holdouts have no occupied-cell overlap with their respective training events in this dataset."
    ),
)
replace(
    "The spread shows why the mean alone is an incomplete description of transfer. With one Bihar event, the results cannot distinguish regional effects from event-specific differences in predictors, observation windows, or inventory quality.\n\n",
    r"""Figure~\ref{fig:event_comparison} shows where the advantage over logistic regression occurs. The archived M21 gains are 0.0414 and 0.0228 in Assam 2020 and 2022, and 0.0021 in Bihar. Logistic regression is ahead by 0.0006 in Kerala. Variation across events exceeds these within-event differences. The archived results leave open whether the more complex model offers a reliable gain in previously unsampled regions. With one Bihar event, the results cannot distinguish regional effects from event-specific differences in predictors, observation windows, or inventory quality.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/event_auc_comparison.pdf}
\caption{Provisional ROC-AUC by held-out event for logistic regression, H2 Soft-Voting, and M21 Extra Trees. Each point is a single fold from the repository's main per-fold CSV \cite{repo}. Scores measure agreement with the radar-derived labels.}
\label{fig:event_comparison}
\end{figure}

""",
)
replace(
    r"Spatial & M21 Extra Trees & 0.9086 & 0.8368 & 0.7194\\" + "\n",
    r"Spatial & M21 Extra Trees & 0.9086 & 0.8368 & 0.7194\\" + "\n"
    r"Spatial & Logistic regression & 0.8918 & 0.8212 & 0.6967\\" + "\n",
)
replace(
    r"Event & H2 Soft-Voting & 0.8579 & 0.7898 & 0.6617\\" + "\n",
    r"Event & H2 Soft-Voting & 0.8579 & 0.7898 & 0.6617\\" + "\n"
    r"Event & Logistic regression & 0.8509 & 0.7952 & 0.6777\\" + "\n",
)
replace(
    "These files document distinct score sets, but the snapshot does not establish what changed between their evaluations.",
    "These files document distinct score sets. The snapshot does not establish what changed between their evaluations. The current runner resumes completed folds by model, protocol, and fold number without verifying input hashes or training settings.",
)
replace(
    "WorldCover 2021 postdates three events and predates Assam 2022. Spatial folds lack a buffer, and event holdout can share geography in Assam.",
    r"WorldCover 2021 postdates three events and predates Assam 2022. The surface-water occurrence mask aggregates observations through 2021 \cite{jrc_v14}, so it incorporates later information for the 2018 and 2020 events. Spatial folds lack a buffer, and the repeated Assam locations limit claims about geographic transfer.",
)
replace(
    "A leave-region-out experiment and buffered spatial folds would test stronger geographic separation.",
    "A leave-region-out experiment that holds out both Assam years together, combined with buffered spatial folds, would test stronger geographic separation. Compare the ranking against logistic regression under each protocol.",
)
replace(
    "The archived outputs identify different leading configurations under the two designs and show substantial variation in Extra Trees performance across held-out events.",
    "The archived outputs identify different leading configurations under the two designs. Extra Trees improves over logistic regression mainly on the two Assam years, whose samples overlap geographically. In the geographically disjoint Bihar and Kerala folds their AUCs are nearly equal.",
)
replace(
    r"""% Adjust the reference break after adding the final figures or changing pagination.
\IEEEtriggeratref{37}
\bibliographystyle{IEEEtran}""",
    r"""% TODO for authors: confirm this disclosure against the final manuscript and
% the target conference's policy. Follow its instructions for blind review.
\section*{Acknowledgment}
OpenAI's ChatGPT (Codex) assisted in drafting and revising the manuscript text, checking bibliography metadata, and preparing the study-window and event comparison figures from the project configuration and archived evaluation outputs.

\bibliographystyle{IEEEtran}""",
)
path.write_text(paper)

bib = Path("outputs/references.bib")
text = bib.read_text()
entry = """@misc{jrc_v14,
  author = {{European Commission Joint Research Centre}},
  title = {{JRC} Global Surface Water Mapping Layers, v1.4},
  howpublished = {Google Earth Engine Data Catalog},
  note = {Occurrence layer, 1984--2021},
  url = {https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater}
}
"""
if "@misc{jrc_v14," not in text:
    bib.write_text(text + "\n" + entry)
