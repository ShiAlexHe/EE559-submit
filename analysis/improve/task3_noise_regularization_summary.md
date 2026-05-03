# Task3 Noise and Regularization Experiments

- Task: `task3_mci_conversion`.
- Model family: NumPy one-hidden-layer MLP.
- Tried lower complexity, input noise, feature dropout, label smoothing, and a few combined settings.

## Main Result

- Baseline train-only test BA: 0.6902, ROC: 0.8280.
- Best train-only test BA: `feature_dropout_0.05` with BA=0.7671, ROC=0.8512.
- Baseline refit test BA: 0.7171, ROC: 0.7585.
- Best refit test BA: `lower_complexity_h4_l20.01_iter800` with BA=0.7555, ROC=0.8476.

## Top Test Results

| experiment_name | hidden_size | l2 | max_iter | input_noise_std | feature_dropout | label_smoothing | accuracy | balanced_accuracy | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| feature_dropout_0.05 | 16 | 0.0001 | 2000 | 0.0000 | 0.0500 | 0.0000 | 0.7213 | 0.7671 | 0.6792 | 0.8512 | 0.7383 |
| feature_dropout_0.1 | 16 | 0.0001 | 2000 | 0.0000 | 0.1000 | 0.0000 | 0.6885 | 0.7427 | 0.6545 | 0.8512 | 0.7573 |
| feature_dropout_0.15 | 16 | 0.0001 | 2000 | 0.0000 | 0.1500 | 0.0000 | 0.7541 | 0.7274 | 0.6341 | 0.8146 | 0.6703 |
| combined_h8_l2_1e-3_noise_dropout_smooth | 8 | 0.0010 | 1200 | 0.0300 | 0.1000 | 0.1000 | 0.7541 | 0.7146 | 0.6154 | 0.8012 | 0.6998 |
| lower_complexity_h4_l20.001_iter800 | 4 | 0.0010 | 800 | 0.0000 | 0.0000 | 0.0000 | 0.7213 | 0.7030 | 0.6047 | 0.7902 | 0.5910 |
| label_smoothing_0.05 | 16 | 0.0001 | 2000 | 0.0000 | 0.0000 | 0.0500 | 0.7213 | 0.7030 | 0.6047 | 0.7488 | 0.5999 |
| lower_complexity_h4_l20.001_iter1200 | 4 | 0.0010 | 1200 | 0.0000 | 0.0000 | 0.0000 | 0.6393 | 0.6933 | 0.6071 | 0.7780 | 0.6508 |
| baseline_original_mlp | 16 | 0.0001 | 2000 | 0.0000 | 0.0000 | 0.0000 | 0.7213 | 0.6902 | 0.5854 | 0.8280 | 0.6764 |
| lower_complexity_h8_l20.01_iter1200 | 8 | 0.0100 | 1200 | 0.0000 | 0.0000 | 0.0000 | 0.5738 | 0.6829 | 0.6061 | 0.7768 | 0.6431 |
| lower_complexity_h4_l20.01_iter1200 | 4 | 0.0100 | 1200 | 0.0000 | 0.0000 | 0.0000 | 0.6230 | 0.6811 | 0.5965 | 0.7537 | 0.5929 |
| lower_complexity_h4_l20.01_iter800 | 4 | 0.0100 | 800 | 0.0000 | 0.0000 | 0.0000 | 0.6230 | 0.6811 | 0.5965 | 0.7524 | 0.5903 |
| input_noise_std0.01 | 16 | 0.0001 | 2000 | 0.0100 | 0.0000 | 0.0000 | 0.7049 | 0.6652 | 0.5500 | 0.7768 | 0.6258 |

## Smallest Train-Test BA Gaps

| experiment_name | train_balanced_accuracy | test_balanced_accuracy | train_test_ba_gap |
| --- | --- | --- | --- |
| lower_complexity_h8_l20.01_iter1200 | 0.6911 | 0.6829 | 0.0081 |
| lower_complexity_h8_l20.01_iter800 | 0.6626 | 0.6341 | 0.0285 |
| lower_complexity_h4_l20.01_iter1200 | 0.7963 | 0.6811 | 0.1153 |
| lower_complexity_h4_l20.01_iter800 | 0.7963 | 0.6811 | 0.1153 |
| combined_h8_l2_1e-3_smooth_0.10 | 0.6992 | 0.5829 | 0.1163 |
| lower_complexity_h4_l20.001_iter1200 | 0.8127 | 0.6933 | 0.1194 |
| lower_complexity_h4_l20.001_iter800 | 0.8323 | 0.7030 | 0.1293 |
| feature_dropout_0.05 | 0.9959 | 0.7671 | 0.2289 |
