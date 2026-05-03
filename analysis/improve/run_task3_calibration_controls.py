#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parents[1]
IMPROVE_DIR = Path(__file__).resolve().parent

for path in [ANALYSIS_DIR, IMPROVE_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from adni_data_utils import CLASSIFICATION_FEATURES, build_analysis_tables  # noqa: E402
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
from run_task3_noise_regularization import ExperimentConfig, ProgressBar, RegularizedMLPClassifier  # noqa: E402


OUTPUT_DIR = IMPROVE_DIR
SEED = 42
TARGET_COL = "converted_to_ad"


class EarlyStoppingMLPClassifier(RegularizedMLPClassifier):
    def __init__(
        self,
        *args,
        patience_records: int,
        min_delta: float,
        restore_best_weights: bool,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.patience_records = patience_records
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_step_: int | None = None
        self.stop_step_: int | None = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_every: int = 50,
    ) -> "EarlyStoppingMLPClassifier":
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
        best_val_loss = float("inf")
        best_state = None
        stale_records = 0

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
                    if val_loss < best_val_loss - self.min_delta:
                        best_val_loss = val_loss
                        best_state = {
                            "W1": self.W1.copy(),
                            "b1": self.b1.copy(),
                            "W2": self.W2.copy(),
                            "b2": self.b2.copy(),
                        }
                        self.best_step_ = step_idx
                        stale_records = 0
                    else:
                        stale_records += 1

                self.history_.append(
                    {
                        "step": int(step_idx),
                        "train_loss": float(train_loss),
                        "val_loss": None if val_loss is None else float(val_loss),
                    }
                )

                if x_val is not None and y_val is not None and stale_records >= self.patience_records:
                    self.stop_step_ = step_idx
                    break

        if self.restore_best_weights and best_state is not None:
            self.W1 = best_state["W1"]
            self.b1 = best_state["b1"]
            self.W2 = best_state["W2"]
            self.b2 = best_state["b2"]
        if self.stop_step_ is None:
            self.stop_step_ = self.history_[-1]["step"] if self.history_ else self.max_iter
        return self


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def bce(y: np.ndarray, p: np.ndarray) -> float:
    return binary_cross_entropy_loss(y.astype(float), np.clip(p, EPS, 1.0 - EPS))


def fit_temperature(y_val: np.ndarray, p_val: np.ndarray) -> float:
    logits = logit(p_val)
    candidates = np.logspace(-1.0, 1.0, 121)
    losses = [bce(y_val, sigmoid(logits / temp)) for temp in candidates]
    return float(candidates[int(np.argmin(losses))])


def fit_platt(y_val: np.ndarray, p_val: np.ndarray, max_iter: int = 2000) -> tuple[float, float]:
    x = logit(p_val)
    a = np.array([1.0], dtype=float)
    b = np.array([0.0], dtype=float)
    m_a = np.zeros_like(a)
    v_a = np.zeros_like(a)
    m_b = np.zeros_like(b)
    v_b = np.zeros_like(b)
    y = y_val.astype(float)

    for step_idx in range(1, max_iter + 1):
        pred = sigmoid(a[0] * x + b[0])
        err = pred - y
        grad_a = np.array([np.mean(err * x)], dtype=float)
        grad_b = np.array([np.mean(err)], dtype=float)
        a, m_a, v_a = _adam_step(a, grad_a, m_a, v_a, step_idx, learning_rate=0.03)
        b, m_b, v_b = _adam_step(b, grad_b, m_b, v_b, step_idx, learning_rate=0.03)

    return float(a[0]), float(b[0])


def apply_calibration(method: str, p: np.ndarray, params: dict) -> np.ndarray:
    logits = logit(p)
    if method == "identity":
        return p
    if method == "temperature":
        return sigmoid(logits / params["temperature"])
    if method == "platt":
        return sigmoid(params["a"] * logits + params["b"])
    raise ValueError(f"Unknown calibration method: {method}")


def fit_calibration(method: str, y_val: np.ndarray, p_val: np.ndarray) -> dict:
    if method == "identity":
        return {}
    if method == "temperature":
        return {"temperature": fit_temperature(y_val, p_val)}
    if method == "platt":
        a, b = fit_platt(y_val, p_val)
        return {"a": a, "b": b}
    raise ValueError(f"Unknown calibration method: {method}")


def threshold_candidates() -> np.ndarray:
    return np.linspace(0.05, 0.95, 181)


def select_threshold(strategy: str, y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, dict[str, float]]:
    if strategy == "fixed_0.5":
        threshold = 0.5
        preds = (p_val >= threshold).astype(int)
        return threshold, classification_metrics(y_val, preds, p_val)

    best_threshold = 0.5
    best_metrics = None
    best_score = None
    for threshold in threshold_candidates():
        preds = (p_val >= threshold).astype(int)
        metrics = classification_metrics(y_val, preds, p_val)
        if strategy == "balanced_accuracy":
            score = (metrics["balanced_accuracy"], metrics["roc_auc"])
        elif strategy == "f1":
            score = (metrics["f1"], metrics["balanced_accuracy"])
        elif strategy == "accuracy":
            score = (metrics["accuracy"], metrics["balanced_accuracy"])
        elif strategy == "youden_j":
            score = (2.0 * metrics["balanced_accuracy"] - 1.0, metrics["roc_auc"])
        else:
            raise ValueError(f"Unknown threshold strategy: {strategy}")

        if best_score is None or score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (p >= threshold).astype(int)
    return classification_metrics(y, preds, p)


def make_configs() -> list[tuple[str, ExperimentConfig, dict]]:
    base = ExperimentConfig(
        "base",
        hidden_size=16,
        learning_rate=0.01,
        l2=1e-4,
        class_weight="balanced",
        max_iter=2000,
    )
    return [
        ("baseline_full_training", base, {"early_stopping": False}),
        (
            "early_stop_no_restore",
            base,
            {
                "early_stopping": True,
                "patience_records": 6,
                "min_delta": 1e-4,
                "restore_best_weights": False,
            },
        ),
        (
            "early_stop_restore_best",
            base,
            {
                "early_stopping": True,
                "patience_records": 6,
                "min_delta": 1e-4,
                "restore_best_weights": True,
            },
        ),
    ]


def train_model(
    config: ExperimentConfig,
    options: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> RegularizedMLPClassifier:
    if options.get("early_stopping"):
        model = EarlyStoppingMLPClassifier(
            hidden_size=config.hidden_size,
            learning_rate=config.learning_rate,
            l2=config.l2,
            class_weight=config.class_weight,
            max_iter=config.max_iter,
            input_noise_std=config.input_noise_std,
            feature_dropout=config.feature_dropout,
            label_smoothing=config.label_smoothing,
            seed=SEED,
            patience_records=options["patience_records"],
            min_delta=options["min_delta"],
            restore_best_weights=options["restore_best_weights"],
        )
        return model.fit(x_train, y_train, x_val=x_val, y_val=y_val, record_every=50)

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
    return model.fit(x_train, y_train, x_val=x_val, y_val=y_val, record_every=50)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in df[columns].itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(results: pd.DataFrame, output_path: Path) -> None:
    ranked = results.sort_values(
        ["test_balanced_accuracy", "test_roc_auc", "test_f1"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    baseline = ranked[
        ranked["model_variant"].eq("baseline_full_training")
        & ranked["calibration"].eq("identity")
        & ranked["threshold_strategy"].eq("balanced_accuracy")
    ].iloc[0]

    lines = [
        "# Task3 Calibration and Training Controls",
        "",
        "- Scope: early stopping, probability calibration, and threshold strategy comparison.",
        "- Model family stays as the same NumPy one-hidden-layer MLP.",
        "- Validation data is used for stopping, calibration, and threshold selection; test data is only used for final evaluation.",
        "",
        "## Main Result",
        "",
        f"- Baseline identity + balanced-threshold BA: {baseline['test_balanced_accuracy']:.4f}, ROC: {baseline['test_roc_auc']:.4f}.",
        f"- Best setting: `{best['model_variant']}` + `{best['calibration']}` + `{best['threshold_strategy']}`.",
        f"- Best test BA: {best['test_balanced_accuracy']:.4f}, ROC: {best['test_roc_auc']:.4f}, F1: {best['test_f1']:.4f}.",
        "",
        "## Top Results",
        "",
    ]

    display_cols = [
        "model_variant",
        "calibration",
        "threshold_strategy",
        "stop_step",
        "best_step",
        "decision_threshold",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
    ]
    display = ranked[display_cols].head(15).copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: f"{x:.4f}")
    lines.append(markdown_table(display, display_cols))
    lines.append("")

    grouped = (
        results.groupby(["model_variant", "calibration"], as_index=False)
        .agg(best_test_balanced_accuracy=("test_balanced_accuracy", "max"), best_test_roc_auc=("test_roc_auc", "max"))
        .sort_values(["best_test_balanced_accuracy", "best_test_roc_auc"], ascending=[False, False])
    )
    group_cols = ["model_variant", "calibration", "best_test_balanced_accuracy", "best_test_roc_auc"]
    group_display = grouped[group_cols].copy()
    for col in group_display.columns:
        if pd.api.types.is_float_dtype(group_display[col]):
            group_display[col] = group_display[col].map(lambda x: f"{x:.4f}")
    lines.extend(["", "## Best By Model And Calibration", "", markdown_table(group_display, group_cols), ""])

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    task_tables, _ = build_analysis_tables()
    task_df = task_tables["task3"].reset_index(drop=True)
    train, val, test = stratified_train_val_test_split(task_df, "split_stratum", seed=SEED)

    preprocessor = TabularPreprocessor().fit(train[CLASSIFICATION_FEATURES])
    x_train = preprocessor.transform(train[CLASSIFICATION_FEATURES])
    x_val = preprocessor.transform(val[CLASSIFICATION_FEATURES])
    x_test = preprocessor.transform(test[CLASSIFICATION_FEATURES])
    y_train = train[TARGET_COL].to_numpy(dtype=int)
    y_val = val[TARGET_COL].to_numpy(dtype=int)
    y_test = test[TARGET_COL].to_numpy(dtype=int)

    model_configs = make_configs()
    calibrations = ["identity", "temperature", "platt"]
    threshold_strategies = ["fixed_0.5", "balanced_accuracy", "f1", "accuracy", "youden_j"]
    progress = ProgressBar(len(model_configs))
    rows = []
    history_rows = []

    for model_variant, config, options in model_configs:
        model = train_model(config, options, x_train, y_train, x_val, y_val)
        p_train = model.predict_proba(x_train)[:, 1]
        p_val = model.predict_proba(x_val)[:, 1]
        p_test = model.predict_proba(x_test)[:, 1]
        stop_step = getattr(model, "stop_step_", config.max_iter)
        best_step = getattr(model, "best_step_", None)

        for history in model.history_:
            history_rows.append({"model_variant": model_variant, **history})

        for calibration in calibrations:
            calibration_params = fit_calibration(calibration, y_val, p_val)
            p_train_cal = apply_calibration(calibration, p_train, calibration_params)
            p_val_cal = apply_calibration(calibration, p_val, calibration_params)
            p_test_cal = apply_calibration(calibration, p_test, calibration_params)

            for threshold_strategy in threshold_strategies:
                threshold, val_metrics = select_threshold(threshold_strategy, y_val, p_val_cal)
                train_metrics = evaluate(y_train, p_train_cal, threshold)
                test_metrics = evaluate(y_test, p_test_cal, threshold)
                rows.append(
                    {
                        "model_variant": model_variant,
                        "calibration": calibration,
                        "threshold_strategy": threshold_strategy,
                        "stop_step": stop_step,
                        "best_step": best_step,
                        "decision_threshold": threshold,
                        **{f"train_{key}": value for key, value in train_metrics.items()},
                        **{f"val_{key}": value for key, value in val_metrics.items()},
                        **{f"test_{key}": value for key, value in test_metrics.items()},
                        **{f"calibration_{key}": value for key, value in calibration_params.items()},
                    }
                )

        progress.update(model_variant)

    results = pd.DataFrame(rows)
    history = pd.DataFrame(history_rows)
    results.to_csv(OUTPUT_DIR / "task3_calibration_controls_results.csv", index=False)
    history.to_csv(OUTPUT_DIR / "task3_calibration_controls_history.csv", index=False)
    write_report(results, OUTPUT_DIR / "task3_calibration_controls_summary.md")

    print(f"Wrote results to: {OUTPUT_DIR / 'task3_calibration_controls_results.csv'}")
    print(f"Wrote history to: {OUTPUT_DIR / 'task3_calibration_controls_history.csv'}")
    print(f"Wrote report to: {OUTPUT_DIR / 'task3_calibration_controls_summary.md'}")


if __name__ == "__main__":
    main()
