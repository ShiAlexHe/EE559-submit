# Task3 Early Stopping K-Fold Check

- Folds: 5
- Compared original full-training MLP against `early_stop_no_restore`.
- Thresholds are selected inside each outer training fold by an inner validation split.
- Positive delta means better than the original MLP baseline on the same outer fold.

| variant | test_balanced_accuracy_mean | test_accuracy_mean | test_f1_mean | test_roc_auc_mean | train_test_ba_gap_mean | stop_step_mean | delta_ba_vs_baseline_mean | delta_ba_vs_baseline_ci95_low | delta_ba_vs_baseline_ci95_high | improved_folds_by_ba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_full_training | 0.6520 | 0.6796 | 0.5304 | 0.6545 | 0.3480 | 2000.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |
| early_stop_no_restore | 0.6222 | 0.6304 | 0.5148 | 0.6483 | 0.3656 | 350.0000 | -0.0298 | -0.0450 | -0.0146 | 0 |

## Readout
- `early_stop_no_restore`: not supported; mean BA=0.6222, delta BA=-0.0298, improved folds=0/5.
