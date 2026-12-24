# What the files in `results/` do and do not show

Read this before quoting any number from this folder. Most files here are
artifacts of exploratory runs: one run per configuration, no confidence
intervals, and several known problems listed below.

## The TCGA classification runs

On this task the positive class is about **0.26%** of samples (the analysis
scripts state "99.74% Class 0, 0.26% Class 1"). Accuracy is therefore a poor
summary: always predicting the negative class scores 0.9974.

`comprehensive_comparison.csv` holds the main runs (plotted in
`figures/Figure1_Performance_Comparison.png`, made by
`experiments/plot_evaluation_summary.py`):

| Model | Version | Accuracy | F1 (positive class) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| GAT | Original | 0.9974 | 0.400 | 0.757 | 0.216 |
| GCN | Original | 0.9974 | 0.400 | 0.761 | 0.039 |
| GraphSAGE | Original | 0.9974 | 0.400 | 0.780 | 0.138 |
| GAT | Fixed | 0.8775 | 0.038 | 0.728 | 0.021 |
| GCN | Fixed | 0.7003 | 0.038 | 0.758 | 0.040 |
| GraphSAGE | Fixed | 0.8775 | 0.038 | 0.749 | 0.034 |

- The "Original" accuracy equals the majority-class rate. All three
  architectures share the same accuracy, precision, recall and F1, which is
  what you get when a handful of positive test cases decide every metric.
- PR-AUC is the informative number here; random ranking scores the
  prevalence, about 0.0026.
- None of these runs supports ranking one architecture above another.

## Results that are not valid estimates

**SMOTE results** — `final_balanced_comparison.csv` ("SMOTE + FOCAL",
"SMOTE + WEIGHTED"), the `*_smote_*` files, and the archived documents that
quote F1 up to 0.999. SMOTE was applied to the whole dataset *before*
cross-validation (`experiments/process_all_data_comprehensive.py`,
`fit_resample(X, y)`), and the training script
(`legacy/enhanced_training_balanced.py`) then split the oversampled data into
folds. Test folds therefore contain synthetic positives interpolated from
training positives, and they are class-balanced: accuracy equals balanced
accuracy in every row of that CSV. These numbers say nothing about
performance at the real 0.26% prevalence.

**"Paper" baseline** — earlier versions compared every run against a "paper"
result (GCN 0.918, GraphSAGE 0.938, GAT 0.954 accuracy) and reported
"improvements" over it. The repository never cited a source and none could be
identified, so those numbers, the files that existed only to show them, and
the figures generated from hard-coded values were removed. To compare
against a published result, add it with its citation to
`experiments/external_baselines.py`; scripts that need a baseline raise until
one is configured.

**Real-clinical pipeline** — `real_clinical_pipeline/real_clinical_pipeline_report.md`
reports ROC-AUC 0.458, i.e. worse than random ranking, on that run.

## The reproducible run

`reproducible_baseline_uwbc.json` comes from the command in the root
`README.md` (UCI Wisconsin breast-cancer data, kNN graph, no downloads). It is
the result in this folder that anyone can regenerate.
