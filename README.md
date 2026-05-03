# EE559 Final Project

MRI-based ADNI analysis for three tasks:

- predict baseline `MMSE`
- classify baseline `CN` vs `AD`
- predict whether baseline `MCI` converts to `AD` within 1 to 2 years

## Repository Scope

This public-safe repository is intended to contain:

- analysis code in [`analysis/`](./analysis)
- aggregate summaries, plots, and report markdown in [`analysis_outputs/`](./analysis_outputs)

It intentionally excludes:

- raw ADNI data
- participant-level derived tables
- proposal drafts and the mid-report PDF

## Data Availability

This project uses ADNI data. The official ADNI Data Use Agreement states that users may not further disclose or redistribute the data.

Official policy:

- ADNI Data Sharing and Publication Policy: <https://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_DSP_Policy.pdf>

Because of that restriction, this repository does **not** include:

- `ADNIMERGE2/`
- subject-level CSV exports such as `*_dataset.csv`, `*_split_assignments.csv`, and `*_test_predictions.csv`

## Reproducing the Full Pipeline

To rerun the full preprocessing and modeling pipeline end to end, an approved ADNI user should:

1. Obtain ADNI access directly from ADNI.
2. Place the required `.rda` files under `ADNIMERGE2/data/`.
3. Run the main analysis script:

```bash
python analysis/adni_mri_project.py
```

To regenerate report export formats:

```bash
python analysis/export_report_formats.py
```

## Main Files

- [`analysis/adni_data_utils.py`](./analysis/adni_data_utils.py): cohort construction and feature engineering
- [`analysis/numpy_ml_utils.py`](./analysis/numpy_ml_utils.py): NumPy implementations of preprocessing, models, and metrics
- [`analysis/adni_mri_project.py`](./analysis/adni_mri_project.py): experiment runner for the three project tasks
- [`analysis/export_report_formats.py`](./analysis/export_report_formats.py): export markdown reports to DOCX and Overleaf-ready LaTeX

## Notes

- The public repository keeps aggregate outputs that do not expose participant-level records.
- If you later need a **private** collaborator-only repository for authorized ADNI users, reassess the dataset-sharing scope against your ADNI application and team access list before adding any restricted files.
