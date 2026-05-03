# ADNI Ablation Summary

- This study reuses the existing NumPy-only training pipeline.
- Each task is evaluated with a single necessary model rather than rerunning the full model grid.
- Ablations include feature-group drop tests and leave-one-feature-out tests.

### task1_mmse_regression
- Largest test-RMSE increases after feature removal:
- `drop_mri` removed `brain_frac,ventricles_frac,hippocampus_frac,inflatven_frac,midtemp_mean,inftemp_mean,fusiform_mean,entorhinal_mean`: delta_test_rmse=0.4299, test_rmse=2.6393
- `drop_demographics` removed `age,sex_binary,educ`: delta_test_rmse=0.0968, test_rmse=2.3062
- `drop_educ` removed `educ`: delta_test_rmse=0.0518, test_rmse=2.2612
- `drop_hippocampus_frac` removed `hippocampus_frac`: delta_test_rmse=0.0320, test_rmse=2.2415
- `drop_entorhinal_mean` removed `entorhinal_mean`: delta_test_rmse=0.0318, test_rmse=2.2412

### task2_cn_vs_ad
- Largest test balanced-accuracy drops after feature removal:
- `drop_mmse` removed `mmse_score`: delta_test_balanced_accuracy=-0.0782, test_balanced_accuracy=0.8991, delta_test_roc_auc=-0.0488
- `drop_mmse_score` removed `mmse_score`: delta_test_balanced_accuracy=-0.0782, test_balanced_accuracy=0.8991, delta_test_roc_auc=-0.0488
- `drop_demographics` removed `age,sex_binary,educ`: delta_test_balanced_accuracy=-0.0180, test_balanced_accuracy=0.9592, delta_test_roc_auc=-0.0027
- `drop_mri` removed `brain_frac,ventricles_frac,hippocampus_frac,inflatven_frac,midtemp_mean,inftemp_mean,fusiform_mean,entorhinal_mean`: delta_test_balanced_accuracy=-0.0147, test_balanced_accuracy=0.9626, delta_test_roc_auc=-0.0027
- `drop_sex_binary` removed `sex_binary`: delta_test_balanced_accuracy=-0.0033, test_balanced_accuracy=0.9739, delta_test_roc_auc=-0.0007

### task3_mci_conversion
- Largest test balanced-accuracy drops after feature removal:
- `drop_ventricles_frac` removed `ventricles_frac`: delta_test_balanced_accuracy=-0.2360, test_balanced_accuracy=0.4811, delta_test_roc_auc=-0.1988
- `drop_brain_frac` removed `brain_frac`: delta_test_balanced_accuracy=-0.1994, test_balanced_accuracy=0.5177, delta_test_roc_auc=-0.1488
- `drop_mri` removed `brain_frac,ventricles_frac,hippocampus_frac,inflatven_frac,midtemp_mean,inftemp_mean,fusiform_mean,entorhinal_mean`: delta_test_balanced_accuracy=-0.1762, test_balanced_accuracy=0.5409, delta_test_roc_auc=-0.1415
- `drop_hippocampus_frac` removed `hippocampus_frac`: delta_test_balanced_accuracy=-0.1616, test_balanced_accuracy=0.5555, delta_test_roc_auc=-0.1220
- `drop_mmse_score` removed `mmse_score`: delta_test_balanced_accuracy=-0.1530, test_balanced_accuracy=0.5640, delta_test_roc_auc=-0.2146
