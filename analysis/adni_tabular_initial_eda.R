args <- commandArgs(trailingOnly = TRUE)

dataset_root <- if (length(args) >= 1) {
  args[[1]]
} else {
  "/Users/xinwei/Desktop/USC/EE559/EE559_FP/ADNIMERGE2"
}

output_dir <- if (length(args) >= 2) {
  args[[2]]
} else {
  "analysis_outputs"
}

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

load_rda_object <- function(root, object_name) {
  path <- file.path(root, "data", paste0(object_name, ".rda"))
  env <- new.env(parent = emptyenv())
  suppressWarnings(load(path, envir = env))
  get(object_name, envir = env)
}

safe_pct <- function(x, denom) {
  if (denom == 0) {
    return(NA_real_)
  }
  round(100 * x / denom, 1)
}

count_e4 <- function(x) {
  x <- as.character(x)
  if (is.na(x) || !nzchar(x)) {
    return(NA_integer_)
  }
  alleles <- trimws(unlist(strsplit(x, "/", fixed = TRUE)))
  as.integer(sum(alleles %in% c("e4", "\u03b54")))
}

ADSL <- load_rda_object(dataset_root, "ADSL")
DXSUM <- load_rda_object(dataset_root, "DXSUM")
UCSFSNTVOL <- load_rda_object(dataset_root, "UCSFSNTVOL")

adsl_nrow <- nrow(ADSL)
adsl_ncol <- ncol(ADSL)
dxsum_nrow <- nrow(DXSUM)
dxsum_ncol <- ncol(DXSUM)
hippo_nrow <- nrow(UCSFSNTVOL)
hippo_ncol <- ncol(UCSFSNTVOL)

ADSL$RID <- suppressWarnings(as.integer(as.character(ADSL$SUBJID)))

baseline_codes <- c("bl", "v03", "4_bl")
screen_proxy_codes <- c("bl", "v03", "4_bl", "sc", "v01", "v02", "4_sc", "init")

dx_baseline <- DXSUM[DXSUM$VISCODE %in% baseline_codes, c(
  "RID", "ORIGPROT", "VISCODE", "VISCODE2", "DIAGNOSIS", "DXAD", "DXDDUE",
  "DXCONFID"
)]
dx_baseline <- dx_baseline[!duplicated(dx_baseline$RID), ]

dx_baseline$label_strict <- with(
  dx_baseline,
  ifelse(
    DIAGNOSIS == "CN",
    "CN",
    ifelse(
      DIAGNOSIS == "Dementia" &
        (DXAD == "Yes" | DXDDUE == "Dementia due to Alzheimer's Disease"),
      "AD",
      NA_character_
    )
  )
)

strict_cn_ad <- merge(
  ADSL,
  dx_baseline[, c("RID", "DIAGNOSIS", "DXAD", "DXDDUE", "DXCONFID", "label_strict")],
  by = "RID",
  all = FALSE
)
strict_cn_ad <- strict_cn_ad[!is.na(strict_cn_ad$label_strict), ]
strict_cn_ad$label_bin <- ifelse(strict_cn_ad$label_strict == "AD", 1L, 0L)
strict_cn_ad$sex_binary <- ifelse(
  strict_cn_ad$SEX == "Male",
  1L,
  ifelse(strict_cn_ad$SEX == "Female", 0L, NA_integer_)
)
strict_cn_ad$apoe_e4_count <- vapply(strict_cn_ad$APOE, count_e4, integer(1))

core_features <- c(
  "AGE", "SEX", "sex_binary", "EDUC", "ADASTT13", "CDGLOBAL",
  "CDRSB", "FAQTOTAL", "MMSCORE", "APOE", "apoe_e4_count"
)

model_ready <- strict_cn_ad[, c(
  "RID", "ORIGPROT", "DX", "DIAGNOSIS", "DXCONFID", "label_strict", "label_bin",
  core_features
)]

complete_case_no_apoe <- model_ready[complete.cases(model_ready[, c(
  "AGE", "sex_binary", "EDUC", "ADASTT13", "CDGLOBAL", "CDRSB", "FAQTOTAL",
  "MMSCORE"
)]), ]

complete_case_with_apoe <- model_ready[complete.cases(model_ready[, c(
  "AGE", "sex_binary", "EDUC", "ADASTT13", "CDGLOBAL", "CDRSB", "FAQTOTAL",
  "MMSCORE", "apoe_e4_count"
)]), ]

feature_missingness <- data.frame(
  feature = core_features,
  missing_n = vapply(core_features, function(col) sum(is.na(model_ready[[col]])), integer(1)),
  stringsAsFactors = FALSE
)
feature_missingness$missing_pct <- round(
  100 * feature_missingness$missing_n / nrow(model_ready),
  1
)
feature_missingness <- feature_missingness[order(feature_missingness$missing_pct, feature_missingness$feature), ]

phase_label_counts <- as.data.frame.matrix(table(model_ready$ORIGPROT, model_ready$label_strict))
phase_label_counts$ORIGPROT <- rownames(phase_label_counts)
rownames(phase_label_counts) <- NULL
phase_label_counts <- phase_label_counts[, c("ORIGPROT", "CN", "AD")]
phase_label_counts$cn_to_ad_ratio <- ifelse(
  phase_label_counts$AD > 0,
  round(phase_label_counts$CN / phase_label_counts$AD, 2),
  NA_real_
)

confidence_counts <- as.data.frame.matrix(table(model_ready$label_strict, model_ready$DXCONFID, useNA = "ifany"))
confidence_counts$label_strict <- rownames(confidence_counts)
rownames(confidence_counts) <- NULL

baseline_only_mri <- UCSFSNTVOL[UCSFSNTVOL$VISCODE %in% baseline_codes, c("RID", "VISCODE", "LEFTHIPPO", "RIGHTHIPPO")]
baseline_only_mri <- baseline_only_mri[!duplicated(baseline_only_mri$RID), ]
baseline_or_screen_mri <- UCSFSNTVOL[UCSFSNTVOL$VISCODE %in% screen_proxy_codes, c("RID", "VISCODE", "LEFTHIPPO", "RIGHTHIPPO")]
baseline_or_screen_mri <- baseline_or_screen_mri[!duplicated(baseline_or_screen_mri$RID), ]

mri_base_merge <- merge(model_ready[, c("RID", "label_strict")], baseline_only_mri, by = "RID", all.x = TRUE)
mri_proxy_merge <- merge(model_ready[, c("RID", "label_strict")], baseline_or_screen_mri, by = "RID", all.x = TRUE)

mri_base_merge$has_mri <- !is.na(mri_base_merge$LEFTHIPPO) | !is.na(mri_base_merge$RIGHTHIPPO)
mri_proxy_merge$has_mri <- !is.na(mri_proxy_merge$LEFTHIPPO) | !is.na(mri_proxy_merge$RIGHTHIPPO)

mri_coverage <- data.frame(
  definition = c("strict_baseline_only", "baseline_or_screen_proxy"),
  matched_n = c(sum(mri_base_merge$has_mri), sum(mri_proxy_merge$has_mri)),
  cohort_n = nrow(model_ready),
  coverage_pct = c(
    safe_pct(sum(mri_base_merge$has_mri), nrow(model_ready)),
    safe_pct(sum(mri_proxy_merge$has_mri), nrow(model_ready))
  ),
  stringsAsFactors = FALSE
)

numeric_summary <- function(df, cols, label_col) {
  rows <- list()
  idx <- 1L
  for (col in cols) {
    for (label in sort(unique(df[[label_col]]))) {
      values <- df[df[[label_col]] == label, col]
      rows[[idx]] <- data.frame(
        feature = col,
        label = label,
        n_non_missing = sum(!is.na(values)),
        mean = round(mean(values, na.rm = TRUE), 3),
        sd = round(stats::sd(values, na.rm = TRUE), 3),
        median = round(stats::median(values, na.rm = TRUE), 3),
        stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
  }
  do.call(rbind, rows)
}

numeric_feature_summary <- numeric_summary(
  model_ready,
  c("AGE", "EDUC", "ADASTT13", "CDGLOBAL", "CDRSB", "FAQTOTAL", "MMSCORE"),
  "label_strict"
)

write.csv(
  model_ready,
  file.path(output_dir, "adni_cn_ad_baseline_core.csv"),
  row.names = FALSE
)
write.csv(
  complete_case_no_apoe,
  file.path(output_dir, "adni_cn_ad_baseline_core_complete_case_no_apoe.csv"),
  row.names = FALSE
)
write.csv(
  complete_case_with_apoe,
  file.path(output_dir, "adni_cn_ad_baseline_core_complete_case_with_apoe.csv"),
  row.names = FALSE
)
write.csv(
  feature_missingness,
  file.path(output_dir, "adni_core_feature_missingness.csv"),
  row.names = FALSE
)
write.csv(
  phase_label_counts,
  file.path(output_dir, "adni_phase_label_counts.csv"),
  row.names = FALSE
)
write.csv(
  confidence_counts,
  file.path(output_dir, "adni_dx_confidence_counts.csv"),
  row.names = FALSE
)
write.csv(
  mri_coverage,
  file.path(output_dir, "adni_mri_coverage.csv"),
  row.names = FALSE
)
write.csv(
  numeric_feature_summary,
  file.path(output_dir, "adni_numeric_feature_summary.csv"),
  row.names = FALSE
)

phase_lines <- apply(phase_label_counts, 1, function(row) {
  paste0(
    "- ", row[["ORIGPROT"]], ": CN=", row[["CN"]],
    ", AD=", row[["AD"]],
    ", CN/AD ratio=", row[["cn_to_ad_ratio"]]
  )
})

missing_lines <- apply(feature_missingness, 1, function(row) {
  paste0(
    "- ", row[["feature"]], ": missing ", row[["missing_n"]],
    " (", row[["missing_pct"]], "%)"
  )
})

summary_lines <- c(
  "# ADNI Tabular Initial EDA",
  "",
  "## Data Used",
  paste0("- Dataset root: `", dataset_root, "`"),
  paste0("- `ADSL`: ", adsl_nrow, " rows x ", adsl_ncol, " columns"),
  paste0("- `DXSUM`: ", dxsum_nrow, " rows x ", dxsum_ncol, " columns"),
  paste0("- `UCSFSNTVOL`: ", hippo_nrow, " rows x ", hippo_ncol, " columns"),
  "",
  "## Label Construction",
  "- Baseline diagnosis rows were taken from `DXSUM` using visit codes `bl`, `v03`, and `4_bl`.",
  "- `CN` label: `DIAGNOSIS == \"CN\"`.",
  "- `AD` label: `DIAGNOSIS == \"Dementia\"` and either `DXAD == \"Yes\"` or `DXDDUE == \"Dementia due to Alzheimer's Disease\"`.",
  "",
  "## Cohort Summary",
  paste0("- Strict CN vs AD cohort size: ", nrow(model_ready)),
  paste0("- CN subjects: ", sum(model_ready$label_strict == "CN")),
  paste0("- AD subjects: ", sum(model_ready$label_strict == "AD")),
  paste0(
    "- Complete-case size without APOE: ", nrow(complete_case_no_apoe),
    " (CN=", sum(complete_case_no_apoe$label_strict == "CN"),
    ", AD=", sum(complete_case_no_apoe$label_strict == "AD"), ")"
  ),
  paste0(
    "- Complete-case size with APOE: ", nrow(complete_case_with_apoe),
    " (CN=", sum(complete_case_with_apoe$label_strict == "CN"),
    ", AD=", sum(complete_case_with_apoe$label_strict == "AD"), ")"
  ),
  "",
  "## Phase Imbalance",
  phase_lines,
  "",
  "## Core Feature Missingness",
  missing_lines,
  "",
  "## MRI Coverage Check",
  paste0(
    "- Hippocampal volume table (`UCSFSNTVOL`) strict baseline-only coverage: ",
    mri_coverage$matched_n[1], "/", mri_coverage$cohort_n[1],
    " (", mri_coverage$coverage_pct[1], "%)"
  ),
  paste0(
    "- Hippocampal volume table with baseline/screen proxy codes: ",
    mri_coverage$matched_n[2], "/", mri_coverage$cohort_n[2],
    " (", mri_coverage$coverage_pct[2], "%)"
  ),
  "- Conclusion: raw MRI-derived biomarkers are not a reliable starting point for a baseline-only tabular study unless you build a custom image-visit alignment pipeline.",
  "",
  "## Recommended First-Pass Feature Set",
  "- Keep: `AGE`, `SEX`, `EDUC`, `ADASTT13`, `CDGLOBAL` or `CDRSB`, `FAQTOTAL`, `MMSCORE`.",
  "- Optional: `APOE` or derived `apoe_e4_count` if you are comfortable handling ~13% missingness.",
  "- Avoid in the first milestone: `BMI`, `MOCA`, `AMYSTAT`, `MPACCDIGIT`, `MPACCTRAILSB`, and raw MRI features because of high missingness or phase-dependent availability.",
  "",
  "## Proposal Adjustment Suggestions",
  "- Keep the task as CN vs AD, but explicitly define the AD label from `DXSUM` instead of using `DEM` directly.",
  "- Replace the vague phrase `部分影像提取特征` with either `not used in phase-1` or a concrete derived table and alignment rule.",
  "- Add `ORIGPROT`/study phase awareness to splitting or analysis because later phases are much more CN-heavy than ADNI1.",
  "- Use train-only imputation and standardization inside the model pipeline to avoid leakage.",
  "- Report balanced metrics in addition to Accuracy/F1/AUC. Balanced Accuracy is especially useful here because the class ratio is about 2.6:1."
)

writeLines(summary_lines, file.path(output_dir, "adni_tabular_initial_summary.md"))

cat("Wrote outputs to:", normalizePath(output_dir), "\n")
