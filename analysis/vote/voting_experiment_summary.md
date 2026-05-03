# Voting Experiment

- Tasks: `task2_cn_vs_ad`, `task3_mci_conversion`.
- Base learners are the best non-dummy model from each model family in the existing model-family comparison files.
- Voting methods include hard majority, soft averaging, validation-weighted soft voting, validation-weighted hard voting, and rank averaging.

## task2_cn_vs_ad

- Best single model: `bayesian_mlp_classifier` (BA=0.9773, ROC=0.9987).
- Best voting method: `rank_average` (BA=0.9739, ROC=0.9980).
- Voting BA delta vs best single: -0.0033.

| method_type | method | decision_threshold | test_accuracy | test_balanced_accuracy | test_f1 | test_roc_auc | test_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_model | bayesian_mlp_classifier | 0.3300 | 0.9744 | 0.9773 | 0.9714 | 0.9987 | 0.9984 |
| vote | rank_average | 0.5300 | 0.9744 | 0.9739 | 0.9706 | 0.9980 | 0.9976 |
| single_model | gaussian_naive_bayes | 0.3100 | 0.9744 | 0.9739 | 0.9706 | 0.9920 | 0.9923 |
| single_model | mlp_classifier | 0.2550 | 0.9615 | 0.9626 | 0.9565 | 0.9987 | 0.9984 |
| vote | soft_average | 0.3050 | 0.9615 | 0.9626 | 0.9565 | 0.9987 | 0.9984 |
| vote | weighted_soft_balanced_accuracy | 0.2900 | 0.9615 | 0.9626 | 0.9565 | 0.9987 | 0.9984 |
| vote | weighted_soft_roc_auc | 0.3000 | 0.9615 | 0.9626 | 0.9565 | 0.9987 | 0.9984 |
| vote | hard_majority | 0.5000 | 0.9615 | 0.9626 | 0.9565 | 0.9870 | 0.9684 |
| vote | weighted_hard_balanced_accuracy | 0.2400 | 0.9487 | 0.9545 | 0.9444 | 0.9876 | 0.9698 |
| single_model | logistic_regression | 0.3000 | 0.9487 | 0.9512 | 0.9429 | 0.9973 | 0.9968 |

## task3_mci_conversion

- Best single model: `gaussian_naive_bayes` (BA=0.7774, ROC=0.8146).
- Best voting method: `hard_majority` (BA=0.7433, ROC=0.8537).
- Voting BA delta vs best single: -0.0341.

| method_type | method | decision_threshold | test_accuracy | test_balanced_accuracy | test_f1 | test_roc_auc | test_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_model | gaussian_naive_bayes | 0.3700 | 0.7869 | 0.7774 | 0.6977 | 0.8146 | 0.6224 |
| vote | hard_majority | 0.5000 | 0.6721 | 0.7433 | 0.6552 | 0.8537 | 0.6835 |
| vote | weighted_hard_balanced_accuracy | 0.4200 | 0.6721 | 0.7433 | 0.6552 | 0.8451 | 0.6902 |
| single_model | mlp_classifier | 0.2250 | 0.6885 | 0.7171 | 0.6275 | 0.7585 | 0.6385 |
| vote | weighted_soft_roc_auc | 0.1850 | 0.6230 | 0.7067 | 0.6230 | 0.8427 | 0.7398 |
| vote | weighted_soft_balanced_accuracy | 0.2050 | 0.6230 | 0.7067 | 0.6230 | 0.8415 | 0.7408 |
| vote | soft_average | 0.2050 | 0.5410 | 0.6457 | 0.5758 | 0.8512 | 0.7312 |
| vote | rank_average | 0.2800 | 0.4918 | 0.6220 | 0.5634 | 0.8500 | 0.7371 |
| single_model | logistic_regression | 0.1750 | 0.4590 | 0.5976 | 0.5479 | 0.8073 | 0.6839 |
| single_model | bayesian_mlp_classifier | 0.7250 | 0.6885 | 0.5250 | 0.0952 | 0.7720 | 0.5908 |
