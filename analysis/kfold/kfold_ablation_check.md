# K-Fold Ablation Check

- Folds: 5
- Candidates come from single-feature ablations that improved the original holdout result.
- Positive signed improvement means the reduced feature set beat the full feature set.

- task1_mmse_regression: 4 candidate(s)
- task2_cn_vs_ad: 3 candidate(s)
- task3_mci_conversion: 0 candidate(s)

| task_name | candidate_name | primary_metric | baseline_mean | candidate_mean | signed_improvement_mean | improved_folds | n_folds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| task1_mmse_regression | drop_brain_frac | rmse | 2.0932 | 2.0926 | 0.0006 | 4 | 5 |
| task1_mmse_regression | drop_inftemp_mean | rmse | 2.0932 | 2.0942 | -0.0010 | 2 | 5 |
| task1_mmse_regression | drop_fusiform_mean | rmse | 2.0932 | 2.0946 | -0.0013 | 3 | 5 |
| task1_mmse_regression | drop_inflatven_frac | rmse | 2.0932 | 2.0956 | -0.0024 | 3 | 5 |
| task2_cn_vs_ad | drop_ventricles_frac | balanced_accuracy | 0.9542 | 0.9543 | 0.0001 | 2 | 5 |
| task2_cn_vs_ad | drop_hippocampus_frac | balanced_accuracy | 0.9542 | 0.9469 | -0.0073 | 3 | 5 |
| task2_cn_vs_ad | drop_educ | balanced_accuracy | 0.9542 | 0.9403 | -0.0139 | 1 | 5 |

## Readout
- `task1_mmse_regression` / `drop_brain_frac`: supported across folds; mean signed improvement=0.0006, improved folds=4/5.
- `task1_mmse_regression` / `drop_inftemp_mean`: not supported; mean signed improvement=-0.0010, improved folds=2/5.
- `task1_mmse_regression` / `drop_fusiform_mean`: not supported; mean signed improvement=-0.0013, improved folds=3/5.
- `task1_mmse_regression` / `drop_inflatven_frac`: not supported; mean signed improvement=-0.0024, improved folds=3/5.
- `task2_cn_vs_ad` / `drop_ventricles_frac`: not supported; mean signed improvement=0.0001, improved folds=2/5.
- `task2_cn_vs_ad` / `drop_hippocampus_frac`: not supported; mean signed improvement=-0.0073, improved folds=3/5.
- `task2_cn_vs_ad` / `drop_educ`: not supported; mean signed improvement=-0.0139, improved folds=1/5.
