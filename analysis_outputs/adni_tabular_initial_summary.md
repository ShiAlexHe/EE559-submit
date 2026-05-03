# ADNI Tabular Initial EDA

## Data Used
- Dataset root: `/Users/xinwei/Desktop/USC/EE559/EE559_FP/ADNIMERGE2`
- `ADSL`: 5146 rows x 55 columns
- `DXSUM`: 15881 rows x 42 columns
- `UCSFSNTVOL`: 1874 rows x 16 columns

## Label Construction
- Baseline diagnosis rows were taken from `DXSUM` using visit codes `bl`, `v03`, and `4_bl`.
- `CN` label: `DIAGNOSIS == "CN"`.
- `AD` label: `DIAGNOSIS == "Dementia"` and either `DXAD == "Yes"` or `DXDDUE == "Dementia due to Alzheimer's Disease"`.

## Cohort Summary
- Strict CN vs AD cohort size: 1675
- CN subjects: 1206
- AD subjects: 469
- Complete-case size without APOE: 1639 (CN=1184, AD=455)
- Complete-case size with APOE: 1437 (CN=1015, AD=422)

## Phase Imbalance
- ADNI1: CN=229, AD=193, CN/AD ratio=1.19
- ADNIGO: CN=  1, AD=  0, CN/AD ratio=NA
- ADNI2: CN=293, AD=148, CN/AD ratio=1.98
- ADNI3: CN=378, AD= 73, CN/AD ratio=5.18
- ADNI4: CN=305, AD= 55, CN/AD ratio=5.55

## Core Feature Missingness
- AGE: missing   0 ( 0.0%)
- SEX: missing   0 ( 0.0%)
- sex_binary: missing   0 ( 0.0%)
- CDGLOBAL: missing   2 ( 0.1%)
- CDRSB: missing   2 ( 0.1%)
- EDUC: missing   2 ( 0.1%)
- MMSCORE: missing   2 ( 0.1%)
- ADASTT13: missing  16 ( 1.0%)
- FAQTOTAL: missing  18 ( 1.1%)
- APOE: missing 214 (12.8%)
- apoe_e4_count: missing 214 (12.8%)

## MRI Coverage Check
- Hippocampal volume table (`UCSFSNTVOL`) strict baseline-only coverage: 61/1675 (3.6%)
- Hippocampal volume table with baseline/screen proxy codes: 288/1675 (17.2%)
- Conclusion: raw MRI-derived biomarkers are not a reliable starting point for a baseline-only tabular study unless you build a custom image-visit alignment pipeline.

## Recommended First-Pass Feature Set
- Keep: `AGE`, `SEX`, `EDUC`, `ADASTT13`, `CDGLOBAL` or `CDRSB`, `FAQTOTAL`, `MMSCORE`.
- Optional: `APOE` or derived `apoe_e4_count` if you are comfortable handling ~13% missingness.
- Avoid in the first milestone: `BMI`, `MOCA`, `AMYSTAT`, `MPACCDIGIT`, `MPACCTRAILSB`, and raw MRI features because of high missingness or phase-dependent availability.

## Proposal Adjustment Suggestions
- Keep the task as CN vs AD, but explicitly define the AD label from `DXSUM` instead of using `DEM` directly.
- Replace the vague phrase `部分影像提取特征` with either `not used in phase-1` or a concrete derived table and alignment rule.
- Add `ORIGPROT`/study phase awareness to splitting or analysis because later phases are much more CN-heavy than ADNI1.
- Use train-only imputation and standardization inside the model pipeline to avoid leakage.
- Report balanced metrics in addition to Accuracy/F1/AUC. Balanced Accuracy is especially useful here because the class ratio is about 2.6:1.
