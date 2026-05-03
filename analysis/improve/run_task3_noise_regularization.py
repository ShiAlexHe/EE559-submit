#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from adni_data_utils import CLASSIFICATION_FEATURES, build_analysis_tables  # noqa: E402
from adni_mri_project import best_threshold_by_balanced_accuracy  # noqa: E402
from numpy_ml_utils import (  # noqa: E402
    EPS,
    TabularPreprocessor,
    _adam_step,
    _binary_sample_weights,
    binary_cross_entropy_loss,
    classification_metrics,
    sigmoid,
    stratified_train_val_test_split,
)


SEED = 42
TASK_NAME = "task3_mci_conversion"
TARGET_COL = "converted_to_ad"


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    hidden_size: int
    learning_rate: float
    l2: float
    class_weight: str | None
    max_iter: int
    input_noise_std: float = 0.0
    feature_dropout: float = 0.0
    label_smoothing: float = 0.0

    def as_dict(self) -> dict:
        return {
            "experiment_name": self.experiment_name,
            "hidden_size": self.hidden_size,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "input_noise_std": self.input_noise_std,
            "feature_dropout": self.feature_dropout,
            "label_smoothing": self.label_smoothing,
        }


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


class RegularizedMLPClassifier:
    def __init__(
        self,
        hidden_size: int,
        learning_rate: float,
        l2: float,
        class_weight: str | None,
        max_iter: int,
        input_noise_std: float,
        feature_dropout: float,
        label_smoothing: float,
        seed: int,
    ) -> None:
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.l2 = l2
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.input_noise_std = input_noise_std
        self.feature_dropout = feature_dropout
        self.label_smoothing = label_smoothing
        self.seed = seed
        self.W1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.W2: np.ndarray | None = None
        self.b2: np.ndarray | None = None
        self.history_: list[dict] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_every: int = 50,
    ) -> "RegularizedMLPClassifier":
        n_samples, n_features = x.shape
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(n_features), size=(n_features, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=float)
        self.W2 = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_size), size=(self.hidden_size, 1))
        self.b2 = np.zeros(1, dtype=float)
        sw = _binary_sample_weights(y, self.class_weight).reshape(-1, 1)
        y_target = self._smooth_labels(y).reshape(-1, 1)
        self.history_ = []

        m = {name: np.zeros_like(param) for name, param in self._params().items()}
        v = {name: np.zeros_like(param) for name, param in self._params().items()}

        for step_idx in range(1, self.max_iter + 1):
            x_step = self._augment_batch(x, rng)
            z1 = x_step @ self.W1 + self.b1
            h = np.tanh(z1)
            logits = h @ self.W2 + self.b2
            probs = sigmoid(logits)
            error = (probs - y_target) * sw

            grad_W2 = (h.T @ error) / n_samples + self.l2 * self.W2
            grad_b2 = np.mean(error, axis=0)
            grad_h = error @ self.W2.T
            grad_z1 = grad_h * (1.0 - h * h)
            grad_W1 = (x_step.T @ grad_z1) / n_samples + self.l2 * self.W1
            grad_b1 = np.mean(grad_z1, axis=0)

            grads = {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}
            self._update_params(grads, m, v, step_idx)

            if step_idx % record_every == 0 or step_idx == 1 or step_idx == self.max_iter:
                train_prob = self.predict_proba(x)[:, 1]
                train_loss = binary_cross_entropy_loss(y, train_prob)
                val_loss = None
                if x_val is not None and y_val is not None:
                    val_prob = self.predict_proba(x_val)[:, 1]
                    val_loss = binary_cross_entropy_loss(y_val, val_prob)
                self.history_.append(
                    {
                        "step": int(step_idx),
                        "train_loss": float(train_loss),
                        "val_loss": None if val_loss is None else float(val_loss),
                    }
                )

        return self

    def _smooth_labels(self, y: np.ndarray) -> np.ndarray:
        smoothing = min(max(float(self.label_smoothing), 0.0), 0.49)
        if smoothing <= 0.0:
            return y.astype(float)
        return y.astype(float) * (1.0 - smoothing) + 0.5 * smoothing

    def _augment_batch(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = x
        if self.input_noise_std > 0.0:
            out = out + rng.normal(0.0, self.input_noise_std, size=out.shape)
        if self.feature_dropout > 0.0:
            keep_prob = 1.0 - self.feature_dropout
            mask = rng.binomial(1, keep_prob, size=out.shape).astype(float)
            out = out * mask / max(keep_prob, EPS)
        return out

    def _params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def _update_params(
        self,
        grads: dict[str, np.ndarray],
        m: dict[str, np.ndarray],
        v: dict[str, np.ndarray],
        step_idx: int,
    ) -> None:
        for name, grad in grads.items():
            param, m[name], v[name] = _adam_step(
                self._params()[name],
                grad,
                m[name],
                v[name],
                step_idx,
                self.learning_rate,
            )
            setattr(self, name, param)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.W1 + self.b1)
        probs_pos = sigmoid((h @ self.W2 + self.b2).ravel())
        return np.c_[1.0 - probs_pos, probs_pos]


def make_configs() -> list[ExperimentConfig]:
    base = {
        "hidden_size": 16,
        "learning_rate": 0.01,
        "l2": 1e-4,
        "class_weight": "balanced",
        "max_iter": 2000,
    }
    configs = [ExperimentConfig("baseline_original_mlp", **base)]

    for hidden_size in [4, 8]:
        for l2 in [1e-3, 1e-2]:
            for max_iter in [800, 1200]:
                configs.append(
                    ExperimentConfig(
                        f"lower_complexity_h{hidden_size}_l2{l2:g}_iter{max_iter}",
                        hidden_size=hidden_size,
                        learning_rate=0.01,
                        l2=l2,
                        class_weight="balanced",
                        max_iter=max_iter,
                    )
                )

    for std in [0.01, 0.03, 0.05]:
        configs.append(ExperimentConfig(f"input_noise_std{std:g}", **base, input_noise_std=std))

    for rate in [0.05, 0.10, 0.15]:
        configs.append(ExperimentConfig(f"feature_dropout_{rate:g}", **base, feature_dropout=rate))

    for smoothing in [0.05, 0.10, 0.15]:
        configs.append(ExperimentConfig(f"label_smoothing_{smoothing:g}", **base, label_smoothing=smoothing))

    configs.extend(
        [
            ExperimentConfig(
                "combined_h8_l2_1e-3_noise_0.03",
                hidden_size=8,
                learning_rate=0.01,
                l2=1e-3,
                class_weight="balanced",
                max_iter=1200,
                input_noise_std=0.03,
            ),
            ExperimentConfig(
                "combined_h8_l2_1e-3_dropout_0.10",
                hidden_size=8,
                learning_rate=0.01,
                l2=1e-3,
                class_weight="balanced",
                max_iter=1200,
                feature_dropout=0.10,
            ),
            ExperimentConfig(
                "combined_h8_l2_1e-3_smooth_0.10",
                hidden_size=8,
                learning_rate=0.01,
                l2=1e-3,
                class_weight="balanced",
                max_iter=1200,
                label_smoothing=0.10,
            ),
            ExperimentConfig(
                "combined_h8_l2_1e-3_noise_dropout_smooth",
                hidden_size=8,
                learning_rate=0.01,
                l2=1e-3,
                class_weight="balanced",
                max_iter=1200,
                input_noise_std=0.03,
                feature_dropout=0.10,
                label_smoothing=0.10,
            ),
        ]
    )
    return configs


def evaluate_split(
    model: RegularizedMLPClassifier,
    x: np.ndarray,
    y: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    probs = model.predict_proba(x)[:, 1]
    preds = (probs >= threshold).astype(int)
    return classification_metrics(y, preds, probs)


def run_config(
    config: ExperimentConfig,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    progress: ProgressBar,
) -> tuple[list[dict], list[dict]]:
    preprocessor = TabularPreprocessor().fit(train[feature_cols])
    x_train = preprocessor.transform(train[feature_cols])
    x_val = preprocessor.transform(val[feature_cols])
    x_test = preprocessor.transform(test[feature_cols])
    y_train = train[TARGET_COL].to_numpy(dtype=int)
    y_val = val[TARGET_COL].to_numpy(dtype=int)
    y_test = test[TARGET_COL].to_numpy(dtype=int)

    model = RegularizedMLPClassifier(
        hidden_size=config.hidden_size,
        learning_rate=config.learning_rate,
        l2=config.l2,
        class_weight=config.class_weight,
        max_iter=config.max_iter,
        input_noise_std=config.input_noise_std,
        feature_dropout=config.feature_dropout,
        label_smoothing=config.label_smoothing,
        seed=SEED,
    )
    model.fit(x_train, y_train, x_val=x_val, y_val=y_val, record_every=50)
    val_probs = model.predict_proba(x_val)[:, 1]
    threshold, _ = best_threshold_by_balanced_accuracy(y_val, val_probs)

    metric_rows = []
    for split_name, x, y in [
        ("train", x_train, y_train),
        ("validation", x_val, y_val),
        ("test", x_test, y_test),
    ]:
        metrics = evaluate_split(model, x, y, threshold)
        metric_rows.append(
            {
                **config.as_dict(),
                "split": split_name,
                "n": len(y),
                "decision_threshold": threshold,
                **metrics,
            }
        )

    train_val = pd.concat([train, val], ignore_index=True)
    final_preprocessor = TabularPreprocessor().fit(train_val[feature_cols])
    x_train_val = final_preprocessor.transform(train_val[feature_cols])
    x_test_final = final_preprocessor.transform(test[feature_cols])
    y_train_val = train_val[TARGET_COL].to_numpy(dtype=int)

    final_model = RegularizedMLPClassifier(
        hidden_size=config.hidden_size,
        learning_rate=config.learning_rate,
        l2=config.l2,
        class_weight=config.class_weight,
        max_iter=config.max_iter,
        input_noise_std=config.input_noise_std,
        feature_dropout=config.feature_dropout,
        label_smoothing=config.label_smoothing,
        seed=SEED,
    )
    final_model.fit(x_train_val, y_train_val, record_every=50)
    final_metrics = evaluate_split(final_model, x_test_final, y_test, threshold)
    metric_rows.append(
        {
            **config.as_dict(),
            "split": "test_refit_train_val",
            "n": len(y_test),
            "decision_threshold": threshold,
            **final_metrics,
        }
    )

    history_rows = []
    for row in model.history_:
        history_rows.append({**config.as_dict(), **row})

    progress.update(config.experiment_name)
    return metric_rows, history_rows


def write_report(results: pd.DataFrame, output_path: Path) -> None:
    test_rows = results[results["split"].eq("test")].copy()
    refit_rows = results[results["split"].eq("test_refit_train_val")].copy()
    train_rows = results[results["split"].eq("train")].copy()
    baseline = test_rows[test_rows["experiment_name"].eq("baseline_original_mlp")].iloc[0]
    baseline_refit = refit_rows[refit_rows["experiment_name"].eq("baseline_original_mlp")].iloc[0]

    ranked = test_rows.sort_values(
        ["balanced_accuracy", "roc_auc", "f1"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    best = ranked.iloc[0]

    refit_ranked = refit_rows.sort_values(
        ["balanced_accuracy", "roc_auc", "f1"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    best_refit = refit_ranked.iloc[0]

    lines = [
        "# Task3 Noise and Regularization Experiments",
        "",
        "- Task: `task3_mci_conversion`.",
        "- Model family: NumPy one-hidden-layer MLP.",
        "- Tried lower complexity, input noise, feature dropout, label smoothing, and a few combined settings.",
        "",
        "## Main Result",
        "",
        f"- Baseline train-only test BA: {baseline['balanced_accuracy']:.4f}, ROC: {baseline['roc_auc']:.4f}.",
        f"- Best train-only test BA: `{best['experiment_name']}` with BA={best['balanced_accuracy']:.4f}, ROC={best['roc_auc']:.4f}.",
        f"- Baseline refit test BA: {baseline_refit['balanced_accuracy']:.4f}, ROC: {baseline_refit['roc_auc']:.4f}.",
        f"- Best refit test BA: `{best_refit['experiment_name']}` with BA={best_refit['balanced_accuracy']:.4f}, ROC={best_refit['roc_auc']:.4f}.",
        "",
        "## Top Test Results",
        "",
    ]

    display_cols = [
        "experiment_name",
        "hidden_size",
        "l2",
        "max_iter",
        "input_noise_std",
        "feature_dropout",
        "label_smoothing",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "pr_auc",
    ]
    display = ranked[display_cols].head(12).copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: f"{x:.4f}")
    lines.append("| " + " | ".join(display_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(display_cols)) + " |")
    for row in display.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")

    train_gap = (
        train_rows[["experiment_name", "balanced_accuracy"]]
        .rename(columns={"balanced_accuracy": "train_balanced_accuracy"})
        .merge(
            test_rows[["experiment_name", "balanced_accuracy"]].rename(
                columns={"balanced_accuracy": "test_balanced_accuracy"}
            ),
            on="experiment_name",
            how="inner",
        )
    )
    train_gap["train_test_ba_gap"] = train_gap["train_balanced_accuracy"] - train_gap["test_balanced_accuracy"]
    train_gap = train_gap.sort_values("train_test_ba_gap").head(8)

    lines.extend(["", "## Smallest Train-Test BA Gaps", ""])
    gap_cols = ["experiment_name", "train_balanced_accuracy", "test_balanced_accuracy", "train_test_ba_gap"]
    gap_display = train_gap[gap_cols].copy()
    for col in gap_display.columns:
        if pd.api.types.is_float_dtype(gap_display[col]):
            gap_display[col] = gap_display[col].map(lambda x: f"{x:.4f}")
    lines.append("| " + " | ".join(gap_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(gap_cols)) + " |")
    for row in gap_display.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    task_tables, _ = build_analysis_tables()
    task_df = task_tables["task3"].reset_index(drop=True)
    train, val, test = stratified_train_val_test_split(task_df, "split_stratum", seed=SEED)
    configs = make_configs()
    progress = ProgressBar(len(configs))

    metric_rows = []
    history_rows = []
    for config in configs:
        rows, history = run_config(config, train, val, test, CLASSIFICATION_FEATURES, progress)
        metric_rows.extend(rows)
        history_rows.extend(history)

    results = pd.DataFrame(metric_rows)
    history = pd.DataFrame(history_rows)
    results.to_csv(OUTPUT_DIR / "task3_noise_regularization_results.csv", index=False)
    history.to_csv(OUTPUT_DIR / "task3_noise_regularization_history.csv", index=False)
    write_report(results, OUTPUT_DIR / "task3_noise_regularization_summary.md")

    print(f"Wrote results to: {OUTPUT_DIR / 'task3_noise_regularization_results.csv'}")
    print(f"Wrote history to: {OUTPUT_DIR / 'task3_noise_regularization_history.csv'}")
    print(f"Wrote report to: {OUTPUT_DIR / 'task3_noise_regularization_summary.md'}")


if __name__ == "__main__":
    main()
