# Task3 Calibration and Training Controls

- Scope: early stopping, probability calibration, and threshold strategy comparison.
- Model family stays as the same NumPy one-hidden-layer MLP.
- Validation data is used for stopping, calibration, and threshold selection; test data is only used for final evaluation.

## Main Result

- Baseline identity + balanced-threshold BA: 0.6902, ROC: 0.8280.
- Best setting: `early_stop_no_restore` + `identity` + `balanced_accuracy`.
- Best test BA: 0.7805, ROC: 0.8317, F1: 0.6897.

## Top Results

| model_variant | calibration | threshold_strategy | stop_step | best_step | decision_threshold | test_accuracy | test_balanced_accuracy | test_f1 | test_roc_auc | test_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| early_stop_no_restore | identity | balanced_accuracy | 300 | 1.0000 | 0.0500 | 0.7049 | 0.7805 | 0.6897 | 0.8317 | 0.6670 |
| early_stop_no_restore | identity | f1 | 300 | 1.0000 | 0.0500 | 0.7049 | 0.7805 | 0.6897 | 0.8317 | 0.6670 |
| early_stop_no_restore | identity | youden_j | 300 | 1.0000 | 0.0500 | 0.7049 | 0.7805 | 0.6897 | 0.8317 | 0.6670 |
| early_stop_no_restore | temperature | balanced_accuracy | 300 | 1.0000 | 0.4200 | 0.6557 | 0.7439 | 0.6557 | 0.8317 | 0.6670 |
| early_stop_no_restore | temperature | youden_j | 300 | 1.0000 | 0.4200 | 0.6557 | 0.7439 | 0.6557 | 0.8317 | 0.6670 |
| early_stop_no_restore | platt | balanced_accuracy | 300 | 1.0000 | 0.2900 | 0.6393 | 0.7317 | 0.6452 | 0.8317 | 0.6670 |
| early_stop_no_restore | platt | f1 | 300 | 1.0000 | 0.2900 | 0.6393 | 0.7317 | 0.6452 | 0.8317 | 0.6670 |
| early_stop_no_restore | platt | youden_j | 300 | 1.0000 | 0.2900 | 0.6393 | 0.7317 | 0.6452 | 0.8317 | 0.6670 |
| baseline_full_training | identity | fixed_0.5 | 2000 | nan | 0.5000 | 0.7541 | 0.7018 | 0.5946 | 0.8280 | 0.6764 |
| baseline_full_training | temperature | fixed_0.5 | 2000 | nan | 0.5000 | 0.7541 | 0.7018 | 0.5946 | 0.8280 | 0.6764 |
| baseline_full_training | identity | balanced_accuracy | 2000 | nan | 0.2250 | 0.7213 | 0.6902 | 0.5854 | 0.8280 | 0.6764 |
| baseline_full_training | identity | f1 | 2000 | nan | 0.2250 | 0.7213 | 0.6902 | 0.5854 | 0.8280 | 0.6764 |
| baseline_full_training | identity | accuracy | 2000 | nan | 0.2250 | 0.7213 | 0.6902 | 0.5854 | 0.8280 | 0.6764 |
| baseline_full_training | identity | youden_j | 2000 | nan | 0.2250 | 0.7213 | 0.6902 | 0.5854 | 0.8280 | 0.6764 |
| baseline_full_training | temperature | balanced_accuracy | 2000 | nan | 0.4700 | 0.7213 | 0.6902 | 0.5854 | 0.8280 | 0.6764 |


## Best By Model And Calibration

| model_variant | calibration | best_test_balanced_accuracy | best_test_roc_auc |
| --- | --- | --- | --- |
| early_stop_no_restore | identity | 0.7805 | 0.8317 |
| early_stop_no_restore | temperature | 0.7439 | 0.8317 |
| early_stop_no_restore | platt | 0.7317 | 0.8317 |
| baseline_full_training | identity | 0.7018 | 0.8280 |
| baseline_full_training | temperature | 0.7018 | 0.8280 |
| baseline_full_training | platt | 0.6780 | 0.8280 |
| early_stop_restore_best | temperature | 0.5250 | 0.5500 |
| early_stop_restore_best | identity | 0.5244 | 0.5500 |
| early_stop_restore_best | platt | 0.5134 | 0.4500 |
