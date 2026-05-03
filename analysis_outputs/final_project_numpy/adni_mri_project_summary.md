# ADNI1 MRI Final-Project Summary

## Implementation Check
- This version satisfies the course requirement that model training is implemented with `NumPy` rather than `scikit-learn` estimators.
- `pandas` is used for tabular assembly, `rdata` for reading `.rda`, and `matplotlib` for plots.
- Train/validation/test split, imputation, standardization, metrics, and model optimization are all implemented in local Python modules.
- The Bayesian neural network is implemented as a one-hidden-layer MLP with a Laplace approximation over the output-layer weights around the MAP solution.
- This is a tractable last-layer Laplace BNN, not a full Hessian approximation over every network parameter.

## Experimental Design
- MRI source: `UCSDVOL`.
- Clinical and label sources: `DXSUM`, `MMSE`, `PTDEMOG`.
- Study phase restriction: `ADNI1` only, because `UCSDVOL` baseline/screen MRI coverage is effectively available there.
- Baseline anchor: first diagnosis record with visit code in `{bl, v03, 4_bl}`.
- MRI alignment: nearest `UCSDVOL` record within 180 days of baseline.
- Demographics alignment: nearest `PTDEMOG` record within 365 days of baseline.
- MMSE alignment: nearest `MMSE` record within 180 days of baseline.
- Classification features: MRI structure + demographics + baseline `MMSE` score.
- MCI conversion label: any AD diagnosis between 365 and 730 days after baseline; non-converters must remain AD-free through at least day 730.

## Cohort Sizes
- task1_mmse_regression: n=756, distribution={'MCI': 366, 'CN': 219, 'AD': 171}
- task2_cn_vs_ad: n=391, distribution={'CN': 219, 'AD': 172}
- task3_mci_conversion: n=306, distribution={0: 205, 1: 101}

## Model Results
### task1_mmse_regression
- Best predictive model: `ridge` with params `{"alpha": 100.0}`
- Validation metrics: `{"mae": 1.5934138355444625, "r2": 0.39344667465216676, "rmse": 2.0518512424564483}`
- Test metrics: `{"mae": 1.7781991355462465, "r2": 0.3327081837672625, "rmse": 2.2094235315797173}`
- Interpretable model: `ridge` with top coefficients: educ (0.557); hippocampus_frac (0.524); entorhinal_mean (0.370); midtemp_mean (0.358); age (0.318)
- `bayesian_mlp_regressor` best validation: rmse=2.535, mae=2.006, params=`{"feature_l2": 0.0001, "hidden_size": 16, "learning_rate": 0.01, "max_iter": 1500, "posterior_alpha": 10.0, "posterior_beta": 1.0}`
- `mdn_regressor` best validation: rmse=2.183, mae=1.708, params=`{"hidden_size": 16, "l2": 0.0001, "learning_rate": 0.005, "max_iter": 2000, "n_components": 2}`
### task2_cn_vs_ad
- Best predictive model: `bayesian_mlp_classifier` with params `{"class_weight": null, "feature_l2": 0.0001, "hidden_size": 16, "learning_rate": 0.01, "max_iter": 2000, "mc_samples": 200, "posterior_alpha": 0.01}`
- Validation metrics: `{"accuracy": 1.0, "balanced_accuracy": 1.0, "f1": 1.0, "pr_auc": 1.0, "roc_auc": 1.0}`
- Test metrics: `{"accuracy": 0.9743589743589743, "balanced_accuracy": 0.9772727272727273, "f1": 0.9714285714285714, "pr_auc": 0.9983660130718954, "roc_auc": 0.9986631016042781}`
- Interpretable model: `logistic_regression` with top coefficients: mmse_score (-8.972); inftemp_mean (-1.810); hippocampus_frac (-1.112); brain_frac (-0.704); ventricles_frac (-0.606)
- `bayesian_mlp_classifier` best validation: balanced_accuracy=1.000, roc_auc=1.000, params=`{"class_weight": null, "feature_l2": 0.0001, "hidden_size": 16, "learning_rate": 0.01, "max_iter": 2000, "mc_samples": 200, "posterior_alpha": 0.01}`
### task3_mci_conversion
- Best predictive model: `mlp_classifier` with params `{"class_weight": "balanced", "hidden_size": 16, "l2": 0.0001, "learning_rate": 0.01, "max_iter": 2000}`
- Validation metrics: `{"accuracy": 0.6885245901639344, "balanced_accuracy": 0.6914634146341463, "f1": 0.5957446808510639, "pr_auc": 0.4843228313537631, "roc_auc": 0.6548780487804878}`
- Test metrics: `{"accuracy": 0.6885245901639344, "balanced_accuracy": 0.7170731707317073, "f1": 0.6274509803921569, "pr_auc": 0.638460040898253, "roc_auc": 0.7585365853658537}`
- Interpretable model: `gaussian_naive_bayes` with top coefficients: midtemp_mean (-0.486); inftemp_mean (-0.455); hippocampus_frac (-0.423); inflatven_frac (0.389); fusiform_mean (-0.350)
- `bayesian_mlp_classifier` best validation: balanced_accuracy=0.659, roc_auc=0.624, params=`{"class_weight": null, "feature_l2": 0.0001, "hidden_size": 16, "learning_rate": 0.01, "max_iter": 2000, "mc_samples": 200, "posterior_alpha": 0.1}`

## Output Files
- Feature dictionary: `feature_dictionary.csv`
- task1_mmse_regression dataset: `task1_mmse_regression_dataset.csv`
- task1_mmse_regression tuning results: `task1_mmse_regression_model_search.csv`
- task1_mmse_regression model-family comparison: `task1_mmse_regression_model_family_comparison.csv`
- task1_mmse_regression test predictions: `task1_mmse_regression_test_predictions.csv`
- task1_mmse_regression feature importance: `task1_mmse_regression_feature_importance.csv`
- task1_mmse_regression plot: `task1_mmse_regression_plot.png`
- task1_mmse_regression training history csv: `task1_mmse_regression_training_history.csv`
- task1_mmse_regression training curves: `task1_mmse_regression_training_curves.png`
- task2_cn_vs_ad dataset: `task2_cn_vs_ad_dataset.csv`
- task2_cn_vs_ad tuning results: `task2_cn_vs_ad_model_search.csv`
- task2_cn_vs_ad model-family comparison: `task2_cn_vs_ad_model_family_comparison.csv`
- task2_cn_vs_ad test predictions: `task2_cn_vs_ad_test_predictions.csv`
- task2_cn_vs_ad feature importance: `task2_cn_vs_ad_feature_importance.csv`
- task2_cn_vs_ad plot: `task2_cn_vs_ad_plot.png`
- task2_cn_vs_ad training history csv: `task2_cn_vs_ad_training_history.csv`
- task2_cn_vs_ad training curves: `task2_cn_vs_ad_training_curves.png`
- task3_mci_conversion dataset: `task3_mci_conversion_dataset.csv`
- task3_mci_conversion tuning results: `task3_mci_conversion_model_search.csv`
- task3_mci_conversion model-family comparison: `task3_mci_conversion_model_family_comparison.csv`
- task3_mci_conversion test predictions: `task3_mci_conversion_test_predictions.csv`
- task3_mci_conversion feature importance: `task3_mci_conversion_feature_importance.csv`
- task3_mci_conversion plot: `task3_mci_conversion_plot.png`
- task3_mci_conversion training history csv: `task3_mci_conversion_training_history.csv`
- task3_mci_conversion training curves: `task3_mci_conversion_training_curves.png`
