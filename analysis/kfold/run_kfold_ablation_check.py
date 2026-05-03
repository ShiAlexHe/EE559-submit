#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ANALYSIS_DIR.parent
ABLATION_DIR = ANALYSIS_DIR / "ablation"
OUTPUT_DIR = Path(__file__).resolve().parent

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from adni_data_utils import build_analysis_tables  # noqa: E402
from adni_mri_project import best_threshold_by_balanced_accuracy, predict_outputs  # noqa: E402
from numpy_ml_utils import (  # noqa: E402
    TabularPreprocessor,
    classification_metrics,
    make_model,
    regression_metrics,
)


N_SPLITS = 5
SEED = 42


@dataclass(frozen=True)
class TaskSpec:
    task_name: str
    task_key: str
    task_type: str
    target_col: str
    primary_metric: str
    higher_is_better: bool


TASK_SPECS = {
    "task1_mmse_regression": TaskSpec(
        task_name="task1_mmse_regression",
        task_key="task1",
        task_type="regression",
        target_col="mmse_target",
        primary_metric="rmse",
        higher_is_better=False,
    ),
    "task2_cn_vs_ad": TaskSpec(
        task_name="task2_cn_vs_ad",
        task_key="task2",
        task_type="classification",
        target_col="ad_label",
        primary_metric="balanced_accuracy",
        higher_is_better=True,
    ),
    "task3_mci_conversion": TaskSpec(
        task_name="task3_mci_conversion",
        task_key="task3",
        task_type="classification",
        target_col="converted_to_ad",
        primary_metric="balanced_accuracy",
        higher_is_better=True,
    ),
}


class ProgressBar:
    def __init__(self, total: int, width: int = 28) -> None:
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
        print(f"\r[{bar}] {self.current}/{self.total} {elapsed:6.1f}s  {label[:70]}", end="", flush=True)
        if self.current >= self.total:
            print()


def _split_counts(n_items: int) -> list[int]:
    base = n_items // N_SPLITS
    rem = n_items % N_SPLITS
    return [base + (1 if idx < rem else 0) for idx in range(N_SPLITS)]


def stratified_kfold_indices(df: pd.DataFrame, stratify_col: str, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(N_SPLITS)]

    for _, group in df.groupby(stratify_col):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        counts = _split_counts(len(indices))
        start = 0
        for fold_idx, count in enumerate(counts):
            folds[fold_idx].extend(indices[start : start + count].tolist())
            start += count

    return [np.array(sorted(fold), dtype=int) for fold in folds]


def inner_validation_split(train_df: pd.DataFrame, stratify_col: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []

    for _, group in train_df.groupby(stratify_col):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        n_val = int(round(len(indices) * 0.25))
        n_val = min(max(n_val, 1), len(indices) - 1)
        val_parts.append(train_df.loc[indices[:n_val]])
        train_parts.append(train_df.loc[indices[n_val:]])

    inner_train = pd.concat(train_parts, ignore_index=True)
    inner_val = pd.concat(val_parts, ignore_index=True)
    return inner_train, inner_val


def load_improvement_candidates() -> pd.DataFrame:
    frames = []
    for task_name, spec in TASK_SPECS.items():
        path = ABLATION_DIR / f"{task_name}_ablation.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        baseline_rows = df[df["kind"].eq("baseline")]
        if baseline_rows.empty:
            continue
        full_features = baseline_rows.iloc[0]["retained_features"]
        df = df[df["kind"].eq("single_drop")].copy()
        if df.empty:
            continue

        if spec.task_type == "regression":
            df = df[df["delta_test_rmse"] < 0.0]
            df["original_delta"] = df["delta_test_rmse"]
        else:
            df = df[df["delta_test_balanced_accuracy"] > 0.0]
            df["original_delta"] = df["delta_test_balanced_accuracy"]

        if not df.empty:
            df["full_features"] = full_features
            frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _metric_delta(candidate_value: float, baseline_value: float, higher_is_better: bool) -> float:
    raw_delta = candidate_value - baseline_value
    return raw_delta if higher_is_better else -raw_delta


def evaluate_fold(
    task_df: pd.DataFrame,
    spec: TaskSpec,
    feature_cols: list[str],
    model_name: str,
    params: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> dict[str, float]:
    train = task_df.loc[train_idx].reset_index(drop=True)
    test = task_df.loc[test_idx].reset_index(drop=True)
    target_dtype = float if spec.task_type == "regression" else int

    threshold = None
    if spec.task_type != "regression":
        inner_train, inner_val = inner_validation_split(train, "split_stratum", seed)
        inner_preprocessor = TabularPreprocessor().fit(inner_train[feature_cols])
        x_inner_train = inner_preprocessor.transform(inner_train[feature_cols])
        x_inner_val = inner_preprocessor.transform(inner_val[feature_cols])
        y_inner_train = inner_train[spec.target_col].to_numpy(dtype=target_dtype)
        y_inner_val = inner_val[spec.target_col].to_numpy(dtype=target_dtype)
        threshold_model = make_model(spec.task_type, model_name, params, seed)
        threshold_model.fit(x_inner_train, y_inner_train)
        val_prob = threshold_model.predict_proba(x_inner_val)[:, 1]
        threshold, _ = best_threshold_by_balanced_accuracy(y_inner_val, val_prob)

    preprocessor = TabularPreprocessor().fit(train[feature_cols])
    x_train = preprocessor.transform(train[feature_cols])
    x_test = preprocessor.transform(test[feature_cols])
    y_train = train[spec.target_col].to_numpy(dtype=target_dtype)
    y_test = test[spec.target_col].to_numpy(dtype=target_dtype)

    model = make_model(spec.task_type, model_name, params, seed)
    model.fit(x_train, y_train)

    if spec.task_type == "regression":
        y_pred, _ = predict_outputs(spec.task_type, model, x_test)
        return regression_metrics(y_test, y_pred)

    y_pred, y_prob = predict_outputs(
        spec.task_type,
        model,
        x_test,
        decision_threshold=0.5 if threshold is None else threshold,
    )
    metrics = classification_metrics(y_test, y_pred, y_prob)
    metrics["decision_threshold"] = float(0.5 if threshold is None else threshold)
    return metrics


def summarize_results(fold_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task_name, candidate_name), group in fold_df.groupby(["task_name", "candidate_name"], sort=False):
        spec = TASK_SPECS[task_name]
        metric = spec.primary_metric
        baseline = group[f"baseline_{metric}"].to_numpy(dtype=float)
        candidate = group[f"candidate_{metric}"].to_numpy(dtype=float)
        signed_delta = np.array(
            [_metric_delta(cand, base, spec.higher_is_better) for cand, base in zip(candidate, baseline)],
            dtype=float,
        )
        raw_delta = candidate - baseline
        mean_signed_delta = float(np.mean(signed_delta))
        sd_signed_delta = float(np.std(signed_delta, ddof=1)) if len(signed_delta) > 1 else 0.0
        se_signed_delta = sd_signed_delta / math.sqrt(len(signed_delta)) if len(signed_delta) > 0 else 0.0
        ci_half = 1.96 * se_signed_delta
        rows.append(
            {
                "task_name": task_name,
                "candidate_name": candidate_name,
                "removed_features": group["removed_features"].iloc[0],
                "primary_metric": metric,
                "higher_is_better": spec.higher_is_better,
                "n_folds": len(group),
                "baseline_mean": float(np.mean(baseline)),
                "candidate_mean": float(np.mean(candidate)),
                "raw_delta_mean": float(np.mean(raw_delta)),
                "signed_improvement_mean": mean_signed_delta,
                "signed_improvement_sd": sd_signed_delta,
                "signed_improvement_ci95_low": mean_signed_delta - ci_half,
                "signed_improvement_ci95_high": mean_signed_delta + ci_half,
                "improved_folds": int(np.sum(signed_delta > 0.0)),
            }
        )
    return pd.DataFrame(rows).sort_values(["task_name", "signed_improvement_mean"], ascending=[True, False])


def write_report(summary_df: pd.DataFrame, candidates: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# K-Fold Ablation Check",
        "",
        f"- Folds: {N_SPLITS}",
        "- Candidates come from single-feature ablations that improved the original holdout result.",
        "- Positive signed improvement means the reduced feature set beat the full feature set.",
        "",
    ]

    if candidates.empty:
        lines.extend(["No original ablation improvement candidates were found.", ""])
    else:
        candidate_counts = candidates.groupby("task_name").size().to_dict()
        for task_name in TASK_SPECS:
            lines.append(f"- {task_name}: {candidate_counts.get(task_name, 0)} candidate(s)")
        lines.append("")

    if summary_df.empty:
        lines.append("No k-fold results were generated.")
    else:
        display = summary_df.copy()
        for col in [
            "baseline_mean",
            "candidate_mean",
            "raw_delta_mean",
            "signed_improvement_mean",
            "signed_improvement_ci95_low",
            "signed_improvement_ci95_high",
        ]:
            display[col] = display[col].map(lambda x: f"{x:.4f}")
        cols = [
            "task_name",
            "candidate_name",
            "primary_metric",
            "baseline_mean",
            "candidate_mean",
            "signed_improvement_mean",
            "improved_folds",
            "n_folds",
        ]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for row in display[cols].itertuples(index=False):
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
        lines.append("")
        lines.append("## Readout")
        for row in summary_df.itertuples(index=False):
            supported = row.signed_improvement_mean > 0 and row.signed_improvement_ci95_low > 0
            weak = row.signed_improvement_mean > 0 and row.improved_folds >= 3
            if supported:
                note = "supported across folds"
            elif weak:
                note = "weak or split-sensitive"
            else:
                note = "not supported"
            lines.append(
                f"- `{row.task_name}` / `{row.candidate_name}`: {note}; "
                f"mean signed improvement={row.signed_improvement_mean:.4f}, "
                f"improved folds={row.improved_folds}/{row.n_folds}."
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = load_improvement_candidates()
    candidates_path = OUTPUT_DIR / "kfold_ablation_candidates.csv"
    candidates.to_csv(candidates_path, index=False)

    if candidates.empty:
        write_report(pd.DataFrame(), candidates, OUTPUT_DIR / "kfold_ablation_check.md")
        print(f"No candidates found. Wrote {candidates_path}")
        return

    task_tables, _ = build_analysis_tables()
    total_steps = int(len(candidates) * N_SPLITS)
    progress = ProgressBar(total_steps)
    fold_rows = []

    for candidate in candidates.itertuples(index=False):
        spec = TASK_SPECS[candidate.task_name]
        task_df = task_tables[spec.task_key].reset_index(drop=True)
        folds = stratified_kfold_indices(task_df, "split_stratum", seed=SEED)
        full_features = [feature for feature in str(candidate.full_features).split(",") if feature]
        candidate_features = [feature for feature in str(candidate.retained_features).split(",") if feature]
        params = json.loads(candidate.params_json)

        for fold_idx, test_idx in enumerate(folds, start=1):
            train_idx = np.array(sorted(set(task_df.index) - set(test_idx)), dtype=int)
            fold_seed = SEED + fold_idx
            baseline_metrics = evaluate_fold(
                task_df=task_df,
                spec=spec,
                feature_cols=full_features,
                model_name=candidate.model_name,
                params=params,
                train_idx=train_idx,
                test_idx=test_idx,
                seed=fold_seed,
            )
            candidate_metrics = evaluate_fold(
                task_df=task_df,
                spec=spec,
                feature_cols=candidate_features,
                model_name=candidate.model_name,
                params=params,
                train_idx=train_idx,
                test_idx=test_idx,
                seed=fold_seed,
            )

            row = {
                "task_name": candidate.task_name,
                "candidate_name": candidate.ablation_name,
                "removed_features": candidate.removed_features,
                "fold": fold_idx,
                "model_name": candidate.model_name,
                "n_full_features": len(full_features),
                "n_candidate_features": len(candidate_features),
            }
            for key, value in baseline_metrics.items():
                row[f"baseline_{key}"] = value
            for key, value in candidate_metrics.items():
                row[f"candidate_{key}"] = value
            metric = spec.primary_metric
            row["signed_improvement"] = _metric_delta(
                row[f"candidate_{metric}"],
                row[f"baseline_{metric}"],
                spec.higher_is_better,
            )
            fold_rows.append(row)
            progress.update(f"{candidate.task_name} {candidate.ablation_name} fold {fold_idx}")

    fold_df = pd.DataFrame(fold_rows)
    summary_df = summarize_results(fold_df)

    fold_df.to_csv(OUTPUT_DIR / "kfold_ablation_fold_metrics.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "kfold_ablation_summary.csv", index=False)
    write_report(summary_df, candidates, OUTPUT_DIR / "kfold_ablation_check.md")

    print(f"Wrote fold metrics to: {OUTPUT_DIR / 'kfold_ablation_fold_metrics.csv'}")
    print(f"Wrote summary to: {OUTPUT_DIR / 'kfold_ablation_summary.csv'}")
    print(f"Wrote report to: {OUTPUT_DIR / 'kfold_ablation_check.md'}")


if __name__ == "__main__":
    main()
