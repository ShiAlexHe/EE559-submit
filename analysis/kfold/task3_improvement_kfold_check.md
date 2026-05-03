# Task3 Improvement K-Fold Check

- Folds: 5
- Scope: method 1 lower complexity, method 3 feature dropout, method 4 label smoothing.
- Thresholds are selected inside each outer training fold by an inner validation split.
- Positive `delta_ba_vs_baseline_mean` means better than the original MLP baseline.

| experiment_name | test_balanced_accuracy_mean | test_accuracy_mean | test_f1_mean | test_roc_auc_mean | train_test_ba_gap_mean | delta_ba_vs_baseline_mean | delta_ba_vs_baseline_ci95_low | delta_ba_vs_baseline_ci95_high | improved_folds_by_ba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| method3_feature_dropout_0.05 | 0.6127 | 0.6240 | 0.4971 | 0.6307 | 0.3318 | 0.0243 | -0.0069 | 0.0554 | 3 |
| method1_lower_complexity_h4_l2_0.01_iter800 | 0.6086 | 0.5261 | 0.5438 | 0.6941 | 0.0575 | 0.0203 | -0.0603 | 0.1008 | 3 |
| baseline_original_mlp | 0.5884 | 0.6076 | 0.4678 | 0.6254 | 0.4116 | 0.0000 | 0.0000 | 0.0000 | 0 |
| method4_label_smoothing_0.05 | 0.5745 | 0.5812 | 0.4693 | 0.5677 | 0.4066 | -0.0139 | -0.0619 | 0.0341 | 2 |

## Readout
- `method3_feature_dropout_0.05`: promising but not stable; mean BA=0.6127, delta BA=+0.0243, improved folds=3/5.
- `method1_lower_complexity_h4_l2_0.01_iter800`: promising but not stable; mean BA=0.6086, delta BA=+0.0203, improved folds=3/5.
- `method4_label_smoothing_0.05`: not supported; mean BA=0.5745, delta BA=-0.0139, improved folds=2/5.
