# Archived drafts and long-form writeups

This directory holds **non-canonical** narrative documents (old reports, planning
notes, and similar). They are kept for project history; **do not** cite them as
reproducible results without tracing claims back to code and your own runs.

The canonical project description is the root `README.md`. A minimal results
template lives in `notebooks/results_summary.ipynb`.

## Known problems in these documents

- **Unsourced "paper" baseline.** Several documents measure progress against
  GCN 0.918, GraphSAGE 0.938 and GAT 0.954 accuracy from an unnamed "paper".
  No source for these numbers exists in the repository; claims of beating
  them ("EXCEEDED", "+6.07%") are meaningless.
- **SMOTE before splitting.** Results labelled SMOTE (F1 up to 0.999) were
  scored on cross-validation folds cut from already-oversampled data, so the
  test folds contained synthetic positives built from training positives.
- **Accuracy on 0.26% prevalence.** "99.74% accuracy" equals always
  predicting the negative class.

See [`results/README.md`](../../results/README.md) for what the results do show.
