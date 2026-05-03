#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ANALYSIS_DIR.parent
MAIN_OUTPUT_DIR = PROJECT_ROOT / "analysis_outputs" / "final_project_numpy"
OUTPUT_DIR = Path(__file__).resolve().parent

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from adni_data_utils import CLASSIFICATION_FEATURES, build_analysis_tables  # noqa: E402
from adni_mri_project import best_threshold_by_balanced_accuracy, predict_outputs  # noqa: E402
from numpy_ml_utils import (  # noqa: E402
    TabularPreprocessor,
    classification_metrics,
    make_model,
    select_score,
    stratified_train_val_test_split,
)


SEED = 42
TASKS = {
    "task2_cn_vs_ad": {
        "task_key": "task2",
        "target_col": "ad_label",
        "feature_cols": CLASSIFICATION_FEATURES,
    },
    "task3_mci_conversion": {
        "task_key": "task3",
        "target_col": "converted_to_ad",
        "feature_cols": CLASSIFICATION_FEATURES,
    },
}


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    params: dict


class Progress:
    def __init__(self, total: int, width: int = 30) -> None:
        self.total = max(total, 1)
        self.width = width
        self.current = 0
        self.start = time.time()

    def tick(self, label: str) -> None:
        self.current += 1
        ratio = min(self.current / self.total, 1.0)
        done = int(round(self.width * ratio))
        bar = "#" * done + "-" * (self.width - done)
        elapsed = time.time() - self.start
        print(f"\r[{bar}] {self.current}/{self.total} {elapsed:6.1f}s  {label[:68]}", end="", flush=True)
        if self.current >= self.total:
            print()


def load_model_specs(task_name: str) -> list[ModelSpec]:
    path = MAIN_OUTPUT_DIR / f"{task_name}_model_family_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing model comparison file: {path}")

    df = pd.read_csv(path)
    df = df[~df["model_name"].eq("dummy_majority")].copy()
    df = df.sort_values(["val_balanced_accuracy", "val_roc_auc"], ascending=[False, False])
    return [
        ModelSpec(model_name=row.model_name, params=json.loads(row.params_json))
        for row in df.itertuples(index=False)
    ]


def fit_predict_probs(
    task_name: str,
    model_specs: list[ModelSpec],
    train: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seed: int,
) -> pd.DataFrame:
    preprocessor = TabularPreprocessor().fit(train[feature_cols])
    x_train = preprocessor.transform(train[feature_cols])
    x_eval = preprocessor.transform(eval_df[feature_cols])
    y_train = train[target_col].to_numpy(dtype=int)

    columns = {}
    for idx, spec in enumerate(model_specs):
        model = make_model("classification", spec.model_name, spec.params, seed + idx)
        model.fit(x_train, y_train)
        columns[spec.model_name] = model.predict_proba(x_eval)[:, 1]

    out = pd.DataFrame(columns)
    out.insert(0, "task_name", task_name)
    out.insert(1, "RID", eval_df["RID"].to_numpy())
    out.insert(2, "y_true", eval_df[target_col].to_numpy(dtype=int))
    return out


def _rank_columns(prob_matrix: np.ndarray) -> np.ndarray:
    ranks = np.zeros_like(prob_matrix, dtype=float)
    n_rows = prob_matrix.shape[0]
    if n_rows <= 1:
        return ranks

    for col_idx in range(prob_matrix.shape[1]):
        order = np.argsort(prob_matrix[:, col_idx], kind="mergesort")
        col_ranks = np.empty(n_rows, dtype=float)
        col_ranks[order] = np.arange(n_rows, dtype=float) / (n_rows - 1)
        ranks[:, col_idx] = col_ranks
    return ranks


def _normalize_weights(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=float), 1e-6)
    return values / np.sum(values)


def model_val_metrics(
    model_names: list[str],
    val_probs: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    thresholds = {}
    balanced_accuracy = {}
    roc_auc = {}

    for model_name in model_names:
        threshold, metrics = best_threshold_by_balanced_accuracy(y_val, val_probs[model_name].to_numpy(dtype=float))
        thresholds[model_name] = threshold
        balanced_accuracy[model_name] = metrics["balanced_accuracy"]
        roc_auc[model_name] = metrics["roc_auc"]

    return thresholds, balanced_accuracy, roc_auc


def ensemble_scores(
    method: str,
    model_names: list[str],
    probs: pd.DataFrame,
    thresholds: dict[str, float],
    weights: np.ndarray | None,
) -> np.ndarray:
    prob_matrix = probs[model_names].to_numpy(dtype=float)

    if method == "soft_average":
        return np.mean(prob_matrix, axis=1)
    if method == "weighted_soft_balanced_accuracy":
        return prob_matrix @ weights
    if method == "weighted_soft_roc_auc":
        return prob_matrix @ weights
    if method == "rank_average":
        return np.mean(_rank_columns(prob_matrix), axis=1)

    vote_matrix = np.column_stack(
        [
            (probs[model_name].to_numpy(dtype=float) >= thresholds[model_name]).astype(float)
            for model_name in model_names
        ]
    )
    if method == "hard_majority":
        return np.mean(vote_matrix, axis=1)
    if method == "weighted_hard_balanced_accuracy":
        return vote_matrix @ weights

    raise ValueError(f"Unknown voting method: {method}")


def evaluate_score(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (score >= threshold).astype(int)
    return classification_metrics(y_true, y_pred, score)


def fixed_or_tuned_threshold(method: str, y_val: np.ndarray, val_score: np.ndarray) -> tuple[float, dict[str, float]]:
    if method == "hard_majority":
        threshold = 0.5
        return threshold, evaluate_score(y_val, val_score, threshold)
    return best_threshold_by_balanced_accuracy(y_val, val_score)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in df[columns].itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def run_task(task_name: str, task_config: dict, progress: Progress) -> pd.DataFrame:
    task_tables, _ = build_analysis_tables()
    task_df = task_tables[task_config["task_key"]].reset_index(drop=True)
    feature_cols = task_config["feature_cols"]
    target_col = task_config["target_col"]
    model_specs = load_model_specs(task_name)
    model_names = [spec.model_name for spec in model_specs]

    train, val, test = stratified_train_val_test_split(task_df, "split_stratum", seed=SEED)
    train_val = pd.concat([train, val], ignore_index=True)
    y_val = val[target_col].to_numpy(dtype=int)
    y_test = test[target_col].to_numpy(dtype=int)

    val_probs = fit_predict_probs(task_name, model_specs, train, val, feature_cols, target_col, seed=SEED)
    progress.tick(f"{task_name}: validation base probabilities")
    test_probs = fit_predict_probs(task_name, model_specs, train_val, test, feature_cols, target_col, seed=SEED)
    progress.tick(f"{task_name}: test base probabilities")

    thresholds, val_ba, val_auc = model_val_metrics(model_names, val_probs, y_val)
    ba_weights = _normalize_weights(np.array([val_ba[name] - 0.5 for name in model_names], dtype=float))
    auc_weights = _normalize_weights(np.array([val_auc[name] - 0.5 for name in model_names], dtype=float))

    records = []
    for model_name in model_names:
        threshold = thresholds[model_name]
        val_score = val_probs[model_name].to_numpy(dtype=float)
        test_score = test_probs[model_name].to_numpy(dtype=float)
        val_metrics = evaluate_score(y_val, val_score, threshold)
        test_metrics = evaluate_score(y_test, test_score, threshold)
        records.append(
            {
                "task_name": task_name,
                "method_type": "single_model",
                "method": model_name,
                "members": model_name,
                "decision_threshold": threshold,
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )

    vote_methods = [
        "hard_majority",
        "soft_average",
        "weighted_soft_balanced_accuracy",
        "weighted_soft_roc_auc",
        "weighted_hard_balanced_accuracy",
        "rank_average",
    ]

    for method in vote_methods:
        weights = None
        if "balanced_accuracy" in method:
            weights = ba_weights
        elif "roc_auc" in method:
            weights = auc_weights

        val_score = ensemble_scores(method, model_names, val_probs, thresholds, weights)
        threshold, val_metrics = fixed_or_tuned_threshold(method, y_val, val_score)
        test_score = ensemble_scores(method, model_names, test_probs, thresholds, weights)
        test_metrics = evaluate_score(y_test, test_score, threshold)
        records.append(
            {
                "task_name": task_name,
                "method_type": "vote",
                "method": method,
                "members": ",".join(model_names),
                "decision_threshold": threshold,
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        progress.tick(f"{task_name}: {method}")

    prob_out = test_probs.copy()
    prob_out.to_csv(OUTPUT_DIR / f"{task_name}_vote_test_probabilities.csv", index=False)
    return pd.DataFrame(records)


def write_report(results: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Voting Experiment",
        "",
        "- Tasks: `task2_cn_vs_ad`, `task3_mci_conversion`.",
        "- Base learners are the best non-dummy model from each model family in the existing model-family comparison files.",
        "- Voting methods include hard majority, soft averaging, validation-weighted soft voting, validation-weighted hard voting, and rank averaging.",
        "",
    ]

    for task_name, group in results.groupby("task_name", sort=False):
        sorted_group = group.sort_values(
            ["test_balanced_accuracy", "test_roc_auc", "test_f1"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        best_single = sorted_group[sorted_group["method_type"].eq("single_model")].iloc[0]
        best_vote = sorted_group[sorted_group["method_type"].eq("vote")].iloc[0]
        delta = best_vote["test_balanced_accuracy"] - best_single["test_balanced_accuracy"]

        lines.append(f"## {task_name}")
        lines.append("")
        lines.append(
            f"- Best single model: `{best_single['method']}` "
            f"(BA={best_single['test_balanced_accuracy']:.4f}, ROC={best_single['test_roc_auc']:.4f})."
        )
        lines.append(
            f"- Best voting method: `{best_vote['method']}` "
            f"(BA={best_vote['test_balanced_accuracy']:.4f}, ROC={best_vote['test_roc_auc']:.4f})."
        )
        lines.append(f"- Voting BA delta vs best single: {delta:+.4f}.")
        lines.append("")

        display = sorted_group[
            [
                "method_type",
                "method",
                "decision_threshold",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_f1",
                "test_roc_auc",
                "test_pr_auc",
            ]
        ].copy()
        for col in display.columns:
            if pd.api.types.is_float_dtype(display[col]):
                display[col] = display[col].map(lambda x: f"{x:.4f}")
        lines.append(markdown_table(display, list(display.columns)))
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total_steps = len(TASKS) * (2 + 6)
    progress = Progress(total_steps)
    frames = []

    for task_name, task_config in TASKS.items():
        frames.append(run_task(task_name, task_config, progress))

    results = pd.concat(frames, ignore_index=True)
    results = results.sort_values(
        ["task_name", "test_balanced_accuracy", "test_roc_auc"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    results.to_csv(OUTPUT_DIR / "voting_experiment_results.csv", index=False)
    write_report(results, OUTPUT_DIR / "voting_experiment_summary.md")

    print(f"Wrote results to: {OUTPUT_DIR / 'voting_experiment_results.csv'}")
    print(f"Wrote report to: {OUTPUT_DIR / 'voting_experiment_summary.md'}")


if __name__ == "__main__":
    main()
