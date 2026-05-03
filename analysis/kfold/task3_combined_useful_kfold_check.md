# Task3 Combined Useful Methods K-Fold Check

- Folds: 5
- Combined the two methods that had positive k-fold signals: lower complexity and feature dropout.
- Baseline is the original full MLP setting.
- Thresholds are selected inside each outer training fold by an inner validation split.

| experiment_name | test_balanced_accuracy_mean | test_accuracy_mean | test_f1_mean | test_roc_auc_mean | train_test_ba_gap_mean | delta_ba_vs_baseline_mean | delta_ba_vs_baseline_ci95_low | delta_ba_vs_baseline_ci95_high | improved_folds_by_ba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined_lower_complexity_feature_dropout | 0.6152 | 0.5556 | 0.5393 | 0.6899 | 0.0934 | 0.0268 | -0.0467 | 0.1004 | 3 |
| useful_feature_dropout | 0.6127 | 0.6240 | 0.4971 | 0.6307 | 0.3318 | 0.0243 | -0.0069 | 0.0554 | 3 |
| useful_lower_complexity | 0.6086 | 0.5261 | 0.5438 | 0.6941 | 0.0575 | 0.0203 | -0.0603 | 0.1008 | 3 |
| baseline_original_mlp | 0.5884 | 0.6076 | 0.4678 | 0.6254 | 0.4116 | 0.0000 | 0.0000 | 0.0000 | 0 |

## Readout
- `combined_lower_complexity_feature_dropout`: promising but not stable; mean BA=0.6152, delta BA=+0.0268, improved folds=3/5.
- `useful_feature_dropout`: promising but not stable; mean BA=0.6127, delta BA=+0.0243, improved folds=3/5.
- `useful_lower_complexity`: promising but not stable; mean BA=0.6086, delta BA=+0.0203, improved folds=3/5.
