from __future__ import annotations

from pathlib import Path

import pandas as pd
import rdata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "ADNIMERGE2" / "data"

MRI_FEATURES = [
    "brain_frac",
    "ventricles_frac",
    "hippocampus_frac",
    "inflatven_frac",
    "midtemp_mean",
    "inftemp_mean",
    "fusiform_mean",
    "entorhinal_mean",
]
DEMO_FEATURES = ["age", "sex_binary", "educ"]
ALL_FEATURES = MRI_FEATURES + DEMO_FEATURES
CLASSIFICATION_FEATURES = ALL_FEATURES + ["mmse_score"]


def load_rda(name: str) -> pd.DataFrame:
    parsed = rdata.parser.parse_file(DATA_ROOT / f"{name}.rda")
    converted = rdata.conversion.convert(parsed)
    return converted[name].copy()


def to_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_ptdob(value: object) -> pd.Timestamp:
    if pd.isna(value):
        return pd.NaT
    parts = str(value).split("/")
    if len(parts) != 2:
        return pd.NaT
    month_str, year_str = parts
    try:
        return pd.Timestamp(int(year_str), int(month_str), 15)
    except (TypeError, ValueError):
        return pd.NaT


def baseline_dx_label(dx: pd.DataFrame) -> pd.DataFrame:
    baseline = (
        dx[dx["VISCODE"].isin({"bl", "v03", "4_bl"})]
        .copy()
        .sort_values(["RID", "EXAMDATE"])
        .drop_duplicates("RID", keep="first")
    )
    baseline["baseline_label"] = pd.Series(pd.NA, index=baseline.index, dtype="object")
    baseline.loc[baseline["DIAGNOSIS"].eq("CN"), "baseline_label"] = "CN"
    baseline.loc[baseline["DIAGNOSIS"].eq("MCI"), "baseline_label"] = "MCI"

    ad_mask = baseline["DIAGNOSIS"].eq("Dementia") & (
        baseline["DXAD"].eq("Yes").fillna(False)
        | baseline["DXDDUE"].eq("Dementia due to Alzheimer's Disease").fillna(False)
    )
    baseline.loc[ad_mask, "baseline_label"] = "AD"

    baseline = baseline[baseline["baseline_label"].notna()].copy()
    baseline = baseline.rename(columns={"EXAMDATE": "baseline_date"})
    return baseline


def align_nearest(
    anchor: pd.DataFrame,
    table: pd.DataFrame,
    date_col: str,
    keep_cols: list[str],
    max_days: int,
) -> pd.DataFrame:
    subset_cols = ["RID", date_col] + [col for col in keep_cols if col not in {"RID", date_col}]
    merged = anchor.merge(table[subset_cols], on="RID", how="left")
    merged["day_diff"] = (merged[date_col] - merged["baseline_date"]).abs()
    merged = merged[merged["day_diff"].le(max_days)].copy()
    merged = merged.sort_values(["RID", "day_diff", date_col]).drop_duplicates("RID", keep="first")
    return merged


def engineer_mri_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["brain_frac"] = out["BRAIN"] / out["EICV"]
    out["ventricles_frac"] = out["VENTRICLES"] / out["EICV"]
    out["hippocampus_frac"] = (out["LHIPPOC"] + out["RHIPPOC"]) / out["EICV"]
    out["inflatven_frac"] = (out["LINFLATVEN"] + out["RINFLATVEN"]) / out["EICV"]
    out["midtemp_mean"] = out[["LMIDTEMP", "RMIDTEMP"]].mean(axis=1)
    out["inftemp_mean"] = out[["LINFTEMP", "RINFTEMP"]].mean(axis=1)
    out["fusiform_mean"] = out[["LFUSIFORM", "RFUSIFORM"]].mean(axis=1)
    out["entorhinal_mean"] = out[["LENTORHIN", "RENTORHIN"]].mean(axis=1)
    return out


def build_mci_conversion_labels(
    baseline: pd.DataFrame,
    dx_all: pd.DataFrame,
    conversion_start_day: int = 365,
    conversion_end_day: int = 730,
    stable_nonconverter_day: int = 730,
) -> pd.DataFrame:
    mci_baseline = baseline[baseline["baseline_label"].eq("MCI")][["RID", "baseline_date"]].copy()

    follow = dx_all[["RID", "EXAMDATE", "DIAGNOSIS", "DXAD", "DXDDUE"]].copy()
    follow["is_ad"] = follow["DIAGNOSIS"].eq("Dementia") & (
        follow["DXAD"].eq("Yes").fillna(False)
        | follow["DXDDUE"].eq("Dementia due to Alzheimer's Disease").fillna(False)
    )

    merged = mci_baseline.merge(follow, on="RID", how="left")
    merged["days_from_baseline"] = merged["EXAMDATE"] - merged["baseline_date"]
    merged = merged[merged["days_from_baseline"].ge(conversion_start_day)].copy()

    labels = (
        merged.groupby("RID")
        .apply(
            lambda g: pd.Series(
                {
                    "first_ad_day": g.loc[g["is_ad"], "days_from_baseline"].min() if g["is_ad"].any() else pd.NA,
                    "n_follow_records": len(g),
                    "min_followup_days": g["days_from_baseline"].min(),
                    "max_followup_days": g["days_from_baseline"].max(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    labels["converted_to_ad"] = (
        labels["first_ad_day"].ge(conversion_start_day).fillna(False)
        & labels["first_ad_day"].le(conversion_end_day).fillna(False)
    ).astype(int)

    keep = labels["converted_to_ad"].eq(1) | (
        labels["converted_to_ad"].eq(0) & labels["max_followup_days"].ge(stable_nonconverter_day)
    )
    labels = labels[keep].copy()
    return labels.drop(columns=["first_ad_day"])


def build_analysis_tables() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    dxsum = to_numeric(load_rda("DXSUM"), ["RID", "EXAMDATE"])
    baseline = baseline_dx_label(dxsum)
    baseline = baseline[baseline["ORIGPROT"].eq("ADNI1")].copy()

    ucsdvol = to_numeric(
        load_rda("UCSDVOL"),
        [
            "RID",
            "EXAMDATE",
            "BRAIN",
            "EICV",
            "VENTRICLES",
            "LHIPPOC",
            "RHIPPOC",
            "LINFLATVEN",
            "RINFLATVEN",
            "LMIDTEMP",
            "RMIDTEMP",
            "LINFTEMP",
            "RINFTEMP",
            "LFUSIFORM",
            "RFUSIFORM",
            "LENTORHIN",
            "RENTORHIN",
        ],
    )
    ucsdvol = ucsdvol[
        ucsdvol[["VENTRICLES", "LHIPPOC", "RHIPPOC"]].notna().any(axis=1)
    ].copy()

    ptdemog = to_numeric(load_rda("PTDEMOG"), ["RID", "VISDATE", "PTEDUCAT"])
    ptdemog = ptdemog[ptdemog["ORIGPROT"].eq("ADNI1")].copy()

    mmse = to_numeric(load_rda("MMSE"), ["RID", "VISDATE", "MMSCORE"])
    mmse = mmse[mmse["ORIGPROT"].eq("ADNI1")].copy()

    anchor = baseline[["RID", "baseline_date", "baseline_label", "ORIGPROT"]].copy()

    mri = align_nearest(anchor, ucsdvol, "EXAMDATE", list(ucsdvol.columns), max_days=180)
    mri = engineer_mri_features(mri)
    mri = mri.rename(columns={"day_diff": "mri_day_diff", "VISCODE": "mri_viscode"})

    demo = align_nearest(anchor, ptdemog, "VISDATE", list(ptdemog.columns), max_days=365)
    demo["dob_ts"] = demo["PTDOB"].map(parse_ptdob)
    demo["baseline_ts"] = pd.Timestamp("1970-01-01") + pd.to_timedelta(demo["baseline_date"], unit="D")
    demo["age"] = (demo["baseline_ts"] - demo["dob_ts"]).dt.days / 365.25
    demo["sex"] = demo["PTGENDER"]
    demo["sex_binary"] = demo["sex"].map({"Female": 0.0, "Male": 1.0})
    demo["educ"] = demo["PTEDUCAT"]
    demo = demo.rename(columns={"day_diff": "demo_day_diff", "VISCODE": "demo_viscode"})

    mmse_aligned = align_nearest(anchor, mmse, "VISDATE", list(mmse.columns), max_days=180)
    mmse_aligned = mmse_aligned.rename(
        columns={"day_diff": "mmse_day_diff", "VISCODE": "mmse_viscode", "MMSCORE": "mmse_score"}
    )

    base_dataset = (
        anchor.merge(
            mri[
                [
                    "RID",
                    "mri_viscode",
                    "mri_day_diff",
                    "brain_frac",
                    "ventricles_frac",
                    "hippocampus_frac",
                    "inflatven_frac",
                    "midtemp_mean",
                    "inftemp_mean",
                    "fusiform_mean",
                    "entorhinal_mean",
                ]
            ],
            on="RID",
            how="inner",
        )
        .merge(
            demo[["RID", "demo_viscode", "demo_day_diff", "age", "sex", "sex_binary", "educ"]],
            on="RID",
            how="left",
        )
        .merge(
            mmse_aligned[["RID", "mmse_viscode", "mmse_day_diff", "mmse_score"]],
            on="RID",
            how="left",
        )
    )

    task1 = base_dataset[base_dataset["mmse_score"].notna()].copy()
    task1["mmse_target"] = task1["mmse_score"]
    task1["split_stratum"] = task1["baseline_label"]

    task2 = base_dataset[base_dataset["baseline_label"].isin(["CN", "AD"])].copy()
    task2["ad_label"] = task2["baseline_label"].map({"CN": 0, "AD": 1}).astype(int)
    task2["split_stratum"] = task2["ad_label"]

    task3_labels = build_mci_conversion_labels(baseline, dxsum)
    task3 = (
        base_dataset[base_dataset["baseline_label"].eq("MCI")]
        .merge(task3_labels, on="RID", how="inner")
        .copy()
    )
    task3["split_stratum"] = task3["converted_to_ad"]

    cohort_summary = pd.DataFrame(
        [
            {
                "task_name": "task1_mmse_regression",
                "n_rows": len(task1),
                "distribution": task1["baseline_label"].value_counts().to_dict(),
            },
            {
                "task_name": "task2_cn_vs_ad",
                "n_rows": len(task2),
                "distribution": task2["baseline_label"].value_counts().to_dict(),
            },
            {
                "task_name": "task3_mci_conversion",
                "n_rows": len(task3),
                "distribution": task3["converted_to_ad"].value_counts().to_dict(),
            },
        ]
    )

    return {"task1": task1, "task2": task2, "task3": task3}, cohort_summary


def save_feature_dictionary(output_dir: Path) -> Path:
    feature_dictionary = pd.DataFrame(
        [
            {"feature": "brain_frac", "description": "Whole-brain volume normalized by intracranial volume (EICV)."},
            {"feature": "ventricles_frac", "description": "Ventricle volume normalized by EICV."},
            {"feature": "hippocampus_frac", "description": "Left plus right hippocampal volume normalized by EICV."},
            {"feature": "inflatven_frac", "description": "Left plus right inferior lateral ventricle volume normalized by EICV."},
            {"feature": "midtemp_mean", "description": "Average middle temporal thickness across hemispheres."},
            {"feature": "inftemp_mean", "description": "Average inferior temporal thickness across hemispheres."},
            {"feature": "fusiform_mean", "description": "Average fusiform thickness across hemispheres."},
            {"feature": "entorhinal_mean", "description": "Average entorhinal thickness across hemispheres."},
            {"feature": "age", "description": "Approximate age at baseline derived from PTDOB and baseline date."},
            {"feature": "sex_binary", "description": "Sex encoded as Female=0, Male=1."},
            {"feature": "educ", "description": "Years of education from PTDEMOG."},
        ]
    )
    path = output_dir / "feature_dictionary.csv"
    feature_dictionary.to_csv(path, index=False)
    return path
