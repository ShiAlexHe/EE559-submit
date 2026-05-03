# Simple Ablation Report

This note summarizes the feature-ablation results from the NumPy-only experiments in this folder. The interpretation is based on the change in held-out test performance after removing either one feature or one feature group while keeping the model and its hyperparameters fixed.

## Overall Takeaways

- Task 1 (`MMSE` regression) relies mainly on MRI structural features.
- Task 2 (`CN` vs `AD`) relies most strongly on baseline `MMSE`.
- Task 3 (`MCI` to `AD` conversion) depends on both MRI and `MMSE`, with several MRI volume features playing a major role.
- A few single-feature removals slightly improve test performance, which suggests redundancy or split-specific noise rather than strong evidence that those features are universally harmful.

## Task 1: MMSE Regression

Most useful:
- The MRI feature group is the most useful part of the input. Removing all MRI features increases test `RMSE` from about `2.21` to `2.64`.
- Among single features, `educ`, `hippocampus_frac`, and `entorhinal_mean` are the most helpful individual variables because removing them causes the largest test `RMSE` increase.

Less useful:
- `sex_binary` has almost no effect on test performance.
- Some MRI variables contribute only weakly on their own even though the MRI group as a whole is important.

Features whose removal slightly improves test performance:
- `fusiform_mean`
- `inflatven_frac`
- `brain_frac`
- `inftemp_mean`

Interpretation:
- MRI is clearly useful for this task overall.
- The slight improvement after removing a few single features likely means those variables are somewhat redundant under the current ridge model.

## Task 2: CN vs AD Classification

Most useful:
- `mmse_score` is the dominant feature. Removing it drops test balanced accuracy from about `0.98` to `0.90`, which is much larger than removing MRI or demographics.
- MRI and demographic features still help, but their marginal contribution is much smaller than `MMSE`.

Less useful:
- Most individual MRI features have only small marginal effects once `MMSE` is present.
- `sex_binary` contributes very little by itself.

Features whose removal slightly improves test performance:
- `hippocampus_frac`
- `ventricles_frac`
- `educ`

Interpretation:
- This task is driven mainly by baseline cognitive status.
- The near-ceiling performance should therefore not be interpreted as MRI-only discrimination strength.

## Task 3: MCI Conversion Classification

Most useful:
- MRI is very important overall. Removing the whole MRI group causes a large drop in both balanced accuracy and ROC-AUC.
- `mmse_score` is also important. Removing it substantially reduces test performance.
- The most influential single MRI variables are:
  - `ventricles_frac`
  - `brain_frac`
  - `hippocampus_frac`

Less useful:
- Demographic variables appear less important than MRI and `MMSE`.
- Some single variables such as `educ` can help validation performance in some runs but do not appear essential on the test split.

Features whose removal slightly improves test performance:
- No single feature shows a clear and convincing test improvement comparable to Task 1 or Task 2.
- Most removals in this task reduce performance, which suggests the prediction problem is harder and depends on several complementary signals.

## Practical Conclusion

If the goal is to keep a compact but effective feature set:
- For Task 1, keep the MRI features and retain `educ`, `hippocampus_frac`, and `entorhinal_mean`.
- For Task 2, definitely keep `mmse_score`; MRI and demographics are secondary.
- For Task 3, keep both MRI and `mmse_score`, especially ventricular, whole-brain, and hippocampal features.

If the goal is to simplify the model input for future experiments:
- Task 1 candidates to test for removal: `fusiform_mean`, `inflatven_frac`, `brain_frac`, `inftemp_mean`
- Task 2 candidates to test for removal: `hippocampus_frac`, `ventricles_frac`, `educ`
- Task 3 should be simplified cautiously because most removals hurt performance.
