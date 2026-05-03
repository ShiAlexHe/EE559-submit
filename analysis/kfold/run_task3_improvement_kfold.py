#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parents[1]
IMPROVE_DIR = ANALYSIS_DIR / "improve"
OUTPUT_DIR = Path(__file__).resolve().parent

for path in [ANALYSIS_DIR, IMPROVE_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from adni_data_utils import CLASSIFICATION_FEATURES, build_analysis_tables  # noqa: E402
from adni_mri_project import best_threshold_by_balanced_accuracy  # noqa: E402
from numpy_ml_utils import TabularPreprocessor, classification_metrics  # noqa: E402
from run_task3_noise_regularization import ExperimentConfig, RegularizedMLPClassifier  # noqa: E402


N_SPLITS = 5
SEED = 42
TASK_NAME = "task3_mci_conversion"
TARGET_COL = "converted_to_ad"


class ProgressBar:
    def __init__(self, total: int, width: int = 30) -> None:
        self.total = max(total, 1)
        self.width = width
        self.current = 0
        self.start = time.time()

    def update(self, label: str) -> None:
        self.current += 1
        ratio = min(self.current / self.total, 1.0)
        done = int(round(self.width * ratio))
        bar = "#" * done + "-" * (self.width - done)
        elapsed = time.time() - self.start
        print(f"\r[{bar}] {self.current}/{self.total} {elapsed:6.1f}s  {label[:68]}", end="", flush=True)
        if self.current >= self.total:
            print()


def experiment_configs() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            "baseline_original_mlp",
            hidden_size=16,
            learning_rate=0.01,
            l2=1e-4,
            class_weight="balanced",
            max_iter=2000,
        ),
        ExperimentConfig(
            "method1_lower_complexity_h4_l2_0.01_iter800",
            hidden_size=4,
            learning_rate=0.01,
            l2=1e-2,
            class_weight="balanced",
            max_iter=800,
        ),
        ExperimentConfig(
            "method3_feature_dropout_0.05",
            hidden_size=16,
            learning_rate=0.01,
            l2=1e-4,
            class_weight="balanced",
            max_iter=2000,
            feature_dropout=0.05,
        ),
        ExperimentConfig(
            "method4_label_smoothing_0.05",
            hidden_size=16,
            learning_rate=0.01,
            l2=1e-4,
            class_weight="balanced",
            max_iter=2000,
            label_smoothing=0.05,
        ),
    ]


def split_counts(n_items: int) -> list[int]:
    base = n_items // N_SPLITS
    rem = n_items % N_SPLITS
    return [base + (1 if idx < rem else 0) for idx in range(N_SPLITS)]


def stratified_kfold_indices(df: pd.DataFrame, stratify_col: str, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(N_SPLITS)]

    for _, group in df.groupby(stratify_col):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        start = 0
        for fold_idx, count in enumerate(split_counts(len(indices))):
            folds[fold_idx].extend(indices[start : start + count].tolist())
            start += count

    return [np.array(sorted(fold), dtype=int) for fold in folds]


def inner_validation_split(train_df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []

    for _, group in train_df.groupby("split_stratum"):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        n_val = int(round(len(indices) * 0.25))
        n_val = min(max(n_val, 1), len(indices) - 1)
        val_parts.append(train_df.loc[indices[:n_val]])
        train_parts.append(train_df.loc[indices[n_val:]])

    return pd.concat(train_parts, ignore_index=True), pd.concat(val_parts, ignore_index=True)


def make_model(config: ExperimentConfig, seed: int) -> RegularizedMLPClassifier:
    return RegularizedMLPClassifier(
        hidden_size=config.hidden_size,
        learning_rate=config.learning_rate,
        l2=config.l2,
        class_weight=config.class_weight,
        max_iter=config.max_iter,
        input_noise_std=config.input_noise_std,
        feature_dropout=config.feature_dropout,
        label_smoothing=config.label_smoothing,
        seed=seed,
    )


def evaluate(
    model: RegularizedMLPClassifier,
    x: np.ndarray,
    y: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    probs = model.predict_proba(x)[:, 1]
    preds = (probs >= threshold).astype(int)
    return classification_metrics(y, preds, probs)


def run_fold(
    task_df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    config: ExperimentConfig,
    fold_idx: int,
) -> dict:
    outer_train = task_df.loc[train_idx].reset_index(drop=True)
    outer_test = task_df.loc[test_idx].reset_index(drop=True)
    inner_train, inner_val = inner_validation_split(outer_train, seed=SEED + fold_idx)

    inner_preprocessor = TabularPreprocessor().fit(inner_train[CLASSIFICATION_FEATURES])
    x_inner_train = inner_preprocessor.transform(inner_train[CLASSIFICATION_FEATURES])
    x_inner_val = inner_preprocessor.transform(inner_val[CLASSIFICATION_FEATURES])
    y_inner_train = inner_train[TARGET_COL].to_numpy(dtype=int)
    y_inner_val = inner_val[TARGET_COL].to_numpy(dtype=int)

    threshold_model = make_model(config, seed=SEED + fold_idx)
    threshold_model.fit(x_inner_train, y_inner_train, x_val=x_inner_val, y_val=y_inner_val)
    val_probs = threshold_model.predict_proba(x_inner_val)[:, 1]
    threshold, val_metrics = best_threshold_by_balanced_accuracy(y_inner_val, val_probs)

    final_preprocessor = TabularPreprocessor().fit(outer_train[CLASSIFICATION_FEATURES])
    x_outer_train = final_preprocessor.transform(outer_train[CLASSIFICATION_FEATURES])
    x_outer_test = final_preprocessor.transform(outer_test[CLASSIFICATION_FEATURES])
    y_outer_train = outer_train[TARGET_COL].to_numpy(dtype=int)
    y_outer_test = outer_test[TARGET_COL].to_numpy(dtype=int)

    final_model = make_model(config, seed=SEED + fold_idx)
    final_model.fit(x_outer_train, y_outer_train)
    train_metrics = evaluate(final_model, x_outer_train, y_outer_train, threshold)
    test_metrics = evaluate(final_model, x_outer_test, y_outer_test, threshold)

    return {
        **config.as_dict(),
        "fold": fold_idx,
        "decision_threshold": threshold,
        **{f"inner_val_{key}": value for key, value in val_metrics.items()},
        **{f"outer_train_{key}": value for key, value in train_metrics.items()},
        **{f"outer_test_{key}": value for key, value in test_metrics.items()},
    }


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    baseline = fold_df[fold_df["experiment_name"].eq("baseline_original_mlp")][
        ["fold", "outer_test_balanced_accuracy", "outer_test_roc_auc", "outer_train_balanced_accuracy"]
    ].rename(
        columns={
            "outer_test_balanced_accuracy": "baseline_test_balanced_accuracy",
            "outer_test_roc_auc": "baseline_test_roc_auc",
            "outer_train_balanced_accuracy": "baseline_train_balanced_accuracy",
        }
    )

    rows = []
    for experiment_name, group in fold_df.groupby("experiment_name", sort=False):
        merged = group.merge(baseline, on="fold", how="left")
        ba_delta = (
            merged["outer_test_balanced_accuracy"].to_numpy(dtype=float)
            - merged["baseline_test_balanced_accuracy"].to_numpy(dtype=float)
        )
        roc_delta = (
            merged["outer_test_roc_auc"].to_numpy(dtype=float)
            - merged["baseline_test_roc_auc"].to_numpy(dtype=float)
        )
        train_gap = (
            merged["outer_train_balanced_accuracy"].to_numpy(dtype=float)
            - merged["outer_test_balanced_accuracy"].to_numpy(dtype=float)
        )
        ba_mean = float(np.mean(ba_delta))
        ba_sd = float(np.std(ba_delta, ddof=1)) if len(ba_delta) > 1 else 0.0
        ba_ci = 1.96 * ba_sd / math.sqrt(len(ba_delta))
        rows.append(
            {
                "experiment_name": experiment_name,
                "n_folds": len(group),
                "test_accuracy_mean": group["outer_test_accuracy"].mean(),
                "test_balanced_accuracy_mean": group["outer_test_balanced_accuracy"].mean(),
                "test_f1_mean": group["outer_test_f1"].mean(),
                "test_roc_auc_mean": group["outer_test_roc_auc"].mean(),
                "test_pr_auc_mean": group["outer_test_pr_auc"].mean(),
                "train_balanced_accuracy_mean": group["outer_train_balanced_accuracy"].mean(),
                "train_test_ba_gap_mean": float(np.mean(train_gap)),
                "delta_ba_vs_baseline_mean": ba_mean,
                "delta_ba_vs_baseline_ci95_low": ba_mean - ba_ci,
                "delta_ba_vs_baseline_ci95_high": ba_mean + ba_ci,
                "delta_roc_vs_baseline_mean": float(np.mean(roc_delta)),
                "improved_folds_by_ba": int(np.sum(ba_delta > 0.0)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["test_balanced_accuracy_mean", "test_roc_auc_mean"],
        ascending=[False, False],
    )


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in df[columns].itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(summary_df: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Task3 Improvement K-Fold Check",
        "",
        f"- Folds: {N_SPLITS}",
        "- Scope: method 1 lower complexity, method 3 feature dropout, method 4 label smoothing.",
        "- Thresholds are selected inside each outer training fold by an inner validation split.",
        "- Positive `delta_ba_vs_baseline_mean` means better than the original MLP baseline.",
        "",
    ]

    display_cols = [
        "experiment_name",
        "test_balanced_accuracy_mean",
        "test_accuracy_mean",
        "test_f1_mean",
        "test_roc_auc_mean",
        "train_test_ba_gap_mean",
        "delta_ba_vs_baseline_mean",
        "delta_ba_vs_baseline_ci95_low",
        "delta_ba_vs_baseline_ci95_high",
        "improved_folds_by_ba",
    ]
    display = summary_df[display_cols].copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: f"{x:.4f}")
    lines.append(markdown_table(display, display_cols))
    lines.append("")
    lines.append("## Readout")

    for row in summary_df.itertuples(index=False):
        if row.experiment_name == "baseline_original_mlp":
            continue
        if row.delta_ba_vs_baseline_mean > 0 and row.delta_ba_vs_baseline_ci95_low > 0:
            note = "supported"
        elif row.delta_ba_vs_baseline_mean > 0 and row.improved_folds_by_ba >= 3:
            note = "promising but not stable"
        else:
            note = "not supported"
        lines.append(
            f"- `{row.experiment_name}`: {note}; "
            f"mean BA={row.test_balanced_accuracy_mean:.4f}, "
            f"delta BA={row.delta_ba_vs_baseline_mean:+.4f}, "
            f"improved folds={row.improved_folds_by_ba}/{row.n_folds}."
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    task_tables, _ = build_analysis_tables()
    task_df = task_tables["task3"].reset_index(drop=True)
    folds = stratified_kfold_indices(task_df, "split_stratum", seed=SEED)
    configs = experiment_configs()
    progress = ProgressBar(len(folds) * len(configs))

    rows = []
    for fold_idx, test_idx in enumerate(folds, start=1):
        train_idx = np.array(sorted(set(task_df.index) - set(test_idx)), dtype=int)
        for config in configs:
            rows.append(run_fold(task_df, train_idx, test_idx, config, fold_idx))
            progress.update(f"fold {fold_idx} {config.experiment_name}")

    fold_df = pd.DataFrame(rows)
    summary_df = summarize(fold_df)
    fold_df.to_csv(OUTPUT_DIR / "task3_improvement_kfold_fold_metrics.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "task3_improvement_kfold_summary.csv", index=False)
    write_report(summary_df, OUTPUT_DIR / "task3_improvement_kfold_check.md")

    print(f"Wrote fold metrics to: {OUTPUT_DIR / 'task3_improvement_kfold_fold_metrics.csv'}")
    print(f"Wrote summary to: {OUTPUT_DIR / 'task3_improvement_kfold_summary.csv'}")
    print(f"Wrote report to: {OUTPUT_DIR / 'task3_improvement_kfold_check.md'}")


if __name__ == "__main__":
    main()
