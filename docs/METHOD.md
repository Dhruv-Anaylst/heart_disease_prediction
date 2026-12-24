# Repeated validation and failure analysis

## The label contract

[heart.csv](../heart.csv) has 13 input fields and a binary `target`. The file lacks a verified label dictionary and subject IDs. A repeated row could reflect a duplicate export or a distinct record with identical values. To avoid identical rows crossing folds, the benchmark collapses exact duplicates and rejects identical features with conflicting labels. It also rejects incomplete, non-finite or nonbinary target data.

The [quality table](../reports/quality.csv) gives 302 distinct rows, with 138 labeled 0 and 164 labeled 1. Distinct rows do not establish distinct people.

## Estimation

- Standardize age, trestbps, chol, thalach and oldpeak. One-hot encode sex, cp, fbs, restecg, exang, slope, ca and thal. Observed codes remain categorical, without inferring clinical meaning.
- For each seed from 20 through 29, create five stratified folds. Fit preprocessing inside each training fold. Compare L2 logistic regression (C = 1) against the fold's label-1 proportion.
- Compute Brier score, log loss and ROC AUC once per complete set of out-of-fold scores. Average the ten values for each model.

| Estimator | Mean Brier ↓ | Mean log loss ↓ | Mean AUC ↑ |
|---|---:|---:|---:|
| Training prevalence | 0.2482 | 0.6895 | 0.4932 |
| Logistic regression | 0.1125 | 0.3670 | 0.9153 |

The baseline AUC can differ slightly from 0.5 because training prevalences vary across folds. Logistic AUC ranges from 0.9104 to 0.9229. The [repeat table](../reports/repeats.csv) describes variation across partitions of the same records. This range is neither a confidence interval nor evidence of transfer to other populations.

## Error analysis

For each partition, divide scores into five equal-width bins, left-inclusive with 1 included in the last bin. Compare mean score to observed label-1 fraction. Marker area reflects bin size. Small bins can fluctuate substantially.

The threshold table uses score ≥ cutoff for label 1. TN, FP, FN and TP refer only to the archive labels. Each row sums to 302. The chart shows mean recall by label and the full range across seeds. No clinical threshold is selected. There is no independent external validation.
