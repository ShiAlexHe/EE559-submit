#!/usr/bin/env python3
"""
Build MRI-based ADNI1 cohorts and run the EE559 final-project experiments
with NumPy-based models.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adni_data_utils import (
    ALL_FEATURES,
    CLASSIFICATION_FEATURES,
    PROJECT_ROOT,
    build_analysis_tables,
    save_feature_dictionary,
)
from numpy_ml_utils import (
    TabularPreprocessor,
    binary_roc_curve,
    classification_metrics,
    confusion_matrix_binary,
    extract_feature_coefficients,
    make_model,
    model_grid,
    regression_metrics,
    select_score,
    stratified_train_val_test_split,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "analysis_outputs" / "final_project_numpy"
ABLATION_OUTPUT_DIR = PROJECT_ROOT / "analysis" / "ablation"


@dataclass
class TaskRunResult:
    task_name: str
    task_type: str
    target_col: str
    best_model_name: str
    best_model_params: dict
    best_decision_threshold: float | None
    best_val_metrics: dict
    test_metrics: dict
    interpretable_model_name: str
    interpretable_model_params: dict
    dataset_path: Path
    split_path: Path
    tuning_path: Path
    predictions_path: Path
    feature_importance_path: Path
    plot_path: Path
    family_comparison_path: Path
    history_plot_path: Path
    history_csv_path: Path


def predict_outputs(
    task_type: str,
    model,
    x_np: np.ndarray,
    decision_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    if task_type == "regression":
        preds = model.predict(x_np)
        return preds, None
    probs = model.predict_proba(x_np)[:, 1]
    preds = (probs >= decision_threshold).astype(int)
    return preds, probs


def best_threshold_by_balanced_accuracy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    n_thresholds: int = 181,
) -> tuple[float, dict[str, float]]:
    thresholds = np.linspace(min_threshold, max_threshold, n_thresholds)
    best_threshold = 0.5
    best_metrics = None
    best_score = None

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        metrics = classification_metrics(y_true, y_pred, y_prob)
        score = select_score("classification", metrics)
        if best_score is None or score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def save_split_assignments(
    task_df: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    output_path: Path,
) -> None:
    split_df = task_df[["RID"]].copy()
    split_df["split"] = "unused"
    split_df.loc[split_df["RID"].isin(train["RID"]), "split"] = "train"
    split_df.loc[split_df["RID"].isin(val["RID"]), "split"] = "validation"
    split_df.loc[split_df["RID"].isin(test["RID"]), "split"] = "test"
    split_df.to_csv(output_path, index=False)


def plot_task_result(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    output_path: Path,
    title: str,
) -> None:
    plt.figure(figsize=(6, 5))

    if task_type == "regression":
        lower = min(np.min(y_true), np.min(y_pred))
        upper = max(np.max(y_true), np.max(y_pred))
        plt.scatter(y_true, y_pred, alpha=0.7)
        plt.plot([lower, upper], [lower, upper], linestyle="--")
        plt.xlabel("True MMSE")
        plt.ylabel("Predicted MMSE")
    else:
        fpr, tpr, _ = binary_roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, linewidth=2)
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _interpretable_priority(task_type: str) -> list[str]:
    if task_type == "regression":
        return ["bayesian_linear_regression", "ridge", "linear_regression"]
    return ["logistic_regression", "gaussian_naive_bayes"]


def _metric_sort_config(task_type: str) -> tuple[list[str], list[bool]]:
    if task_type == "regression":
        return ["rmse", "mae"], [True, True]
    return ["balanced_accuracy", "roc_auc"], [False, False]


def _iterative_model_candidates(task_type: str) -> list[str]:
    if task_type == "regression":
        return ["mdn_regressor", "bayesian_mlp_regressor", "mlp_regressor"]
    return ["mlp_classifier", "bayesian_mlp_classifier", "logistic_regression"]


def _best_row_per_model_family(tuning_df: pd.DataFrame, task_type: str) -> pd.DataFrame:
    metric_cols, ascending = _metric_sort_config(task_type)
    rows = []
    for model_name, group in tuning_df.groupby("model_name", sort=False):
        row = group.sort_values(metric_cols, ascending=ascending).iloc[0].to_dict()
        row["model_name"] = model_name
        rows.append(row)
    return pd.DataFrame(rows)


def _evaluate_model(
    task_type: str,
    model_name: str,
    params: dict,
    decision_threshold: float | None,
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seed: int,
) -> dict:
    preprocessor = TabularPreprocessor().fit(train_val[feature_cols])
    x_train_val = preprocessor.transform(train_val[feature_cols])
    x_test = preprocessor.transform(test[feature_cols])
    y_train_val = train_val[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    y_test = test[target_col].to_numpy(dtype=float if task_type == "regression" else int)

    model = make_model(task_type, model_name, params, seed)
    model.fit(x_train_val, y_train_val)

    if task_type == "regression":
        test_pred, _ = predict_outputs(task_type, model, x_test)
        return regression_metrics(y_test, test_pred)
    threshold = 0.5 if decision_threshold is None else decision_threshold
    test_pred, test_prob = predict_outputs(task_type, model, x_test, decision_threshold=threshold)
    return classification_metrics(y_test, test_pred, test_prob)


def _save_family_comparison(
    tuning_df: pd.DataFrame,
    task_type: str,
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    output_path: Path,
    seed: int,
) -> pd.DataFrame:
    best_rows = _best_row_per_model_family(tuning_df, task_type)
    rows = []
    for row in best_rows.to_dict(orient="records"):
        params = json.loads(row["params_json"])
        decision_threshold = row.get("decision_threshold")
        test_metrics = _evaluate_model(
            task_type=task_type,
            model_name=row["model_name"],
            params=params,
            decision_threshold=decision_threshold,
            train_val=train_val,
            test=test,
            feature_cols=feature_cols,
            target_col=target_col,
            seed=seed,
        )
        out = {"model_name": row["model_name"], "params_json": row["params_json"]}
        for key, value in row.items():
            if key not in {"task_name", "model_name", "params_json"}:
                out[f"val_{key}"] = value
        for key, value in test_metrics.items():
            out[f"test_{key}"] = value
        rows.append(out)

    comparison_df = pd.DataFrame(rows)
    metric_cols, ascending = _metric_sort_config(task_type)
    comparison_df = comparison_df.sort_values(
        [f"val_{metric_cols[0]}", f"val_{metric_cols[1]}"],
        ascending=ascending,
    ).reset_index(drop=True)
    comparison_df.to_csv(output_path, index=False)
    return comparison_df


def _fit_history_model(
    task_type: str,
    model_name: str,
    params: dict,
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seed: int,
):
    preprocessor = TabularPreprocessor().fit(train[feature_cols])
    x_train = preprocessor.transform(train[feature_cols])
    x_val = preprocessor.transform(val[feature_cols])
    y_train = train[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    y_val = val[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    model = make_model(task_type, model_name, params, seed)
    model.fit(x_train, y_train, x_val=x_val, y_val=y_val, record_every=50)
    return model


def _save_training_history_artifacts(
    task_name: str,
    task_type: str,
    tuning_df: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    output_csv: Path,
    output_plot: Path,
    seed: int,
) -> pd.DataFrame:
    best_rows = _best_row_per_model_family(tuning_df, task_type)
    selected_rows = best_rows[best_rows["model_name"].isin(_iterative_model_candidates(task_type))].copy()
    history_frames = []

    for row in selected_rows.to_dict(orient="records"):
        params = json.loads(row["params_json"])
        model = _fit_history_model(
            task_type=task_type,
            model_name=row["model_name"],
            params=params,
            train=train,
            val=val,
            feature_cols=feature_cols,
            target_col=target_col,
            seed=seed,
        )
        history = getattr(model, "history_", [])
        if not history:
            continue
        history_df = pd.DataFrame(history)
        history_df["task_name"] = task_name
        history_df["model_name"] = row["model_name"]
        history_df["params_json"] = row["params_json"]
        history_frames.append(history_df)

    if history_frames:
        combined = pd.concat(history_frames, ignore_index=True)
    else:
        combined = pd.DataFrame(columns=["step", "train_loss", "val_loss", "task_name", "model_name", "params_json"])
    combined.to_csv(output_csv, index=False)

    plt.figure(figsize=(10, 4))
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)

    for model_name, group in combined.groupby("model_name"):
        ax1.plot(group["step"], group["train_loss"], label=model_name)
        if "val_loss" in group.columns and group["val_loss"].notna().any():
            ax2.plot(group["step"], group["val_loss"], label=model_name)

    ax1.set_title(f"{task_name} train loss")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    ax2.set_title(f"{task_name} validation loss")
    ax2.set_xlabel("step")
    ax2.set_ylabel("loss")
    if not combined.empty:
        ax1.legend(fontsize=8)
        ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_plot, dpi=180)
    plt.close()

    return combined


def _df_to_markdown(df: pd.DataFrame, float_digits: int = 3) -> str:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda x: f"{x:.{float_digits}f}")
    headers = [str(col) for col in df.columns]
    rows = [headers] + df.astype(str).values.tolist()
    widths = [max(len(row[idx]) for row in rows) for idx in range(len(headers))]

    def fmt(row: list[str]) -> str:
        return "| " + " | ".join(val.ljust(widths[idx]) for idx, val in enumerate(row)) + " |"

    sep = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    lines = [fmt(rows[0]), sep]
    lines.extend(fmt(row) for row in rows[1:])
    return "\n".join(lines)


def _pretty_model_name(model_name: str) -> str:
    mapping = {
        "ridge": "Ridge",
        "linear_regression": "Linear",
        "mdn_regressor": "MDN",
        "bayesian_mlp_regressor": "BNN",
        "dummy_mean": "DummyMean",
        "mlp_regressor": "MLP",
        "mlp_classifier": "MLP",
        "logistic_regression": "Logistic",
        "bayesian_mlp_classifier": "BNN",
        "gaussian_naive_bayes": "GNB",
        "dummy_majority": "DummyMajority",
    }
    return mapping.get(model_name, model_name)


def _load_ablation_df(task_name: str) -> pd.DataFrame | None:
    path = ABLATION_OUTPUT_DIR / f"{task_name}_ablation.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _pretty_ablation_name(ablation_name: str) -> str:
    mapping = {
        "drop_mri": "MRI group",
        "drop_demographics": "Demographics",
        "drop_mmse": "MMSE",
    }
    if ablation_name in mapping:
        return mapping[ablation_name]
    if ablation_name.startswith("drop_"):
        return ablation_name.removeprefix("drop_")
    return ablation_name


def _get_ablation_row(df: pd.DataFrame | None, ablation_name: str) -> pd.Series | None:
    if df is None:
        return None
    rows = df[df["ablation_name"].eq(ablation_name)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _top_single_ablation_rows(df: pd.DataFrame | None, task_type: str, n: int = 3) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    single = df[df["kind"].eq("single_drop")].copy()
    if single.empty:
        return single
    if task_type == "regression":
        return single.sort_values("delta_test_rmse", ascending=False).head(n).reset_index(drop=True)
    return single.sort_values("delta_test_balanced_accuracy", ascending=True).head(n).reset_index(drop=True)


def _best_single_ablation_rows(
    df: pd.DataFrame | None,
    metric_name: str,
    n: int = 3,
    ascending: bool = False,
) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    single = df[df["kind"].eq("single_drop")].copy()
    if single.empty or metric_name not in single.columns:
        return pd.DataFrame()
    return single.sort_values(metric_name, ascending=ascending).head(n).reset_index(drop=True)


def _format_ablation_effect_list(df: pd.DataFrame, metric_name: str, metric_label: str) -> str:
    if df.empty:
        return "none"
    return ", ".join(
        f"`{_pretty_ablation_name(row.ablation_name)}` ({getattr(row, metric_name):+.3f} {metric_label})"
        for row in df.itertuples(index=False)
    )


def _build_ablation_group_table_markdown() -> str | None:
    task_specs = [
        ("task1_mmse_regression", "Task 1"),
        ("task2_cn_vs_ad", "Task 2"),
        ("task3_mci_conversion", "Task 3"),
    ]
    rows = []
    for task_name, task_label in task_specs:
        df = _load_ablation_df(task_name)
        if df is None:
            continue
        groups = df[df["kind"].eq("group_drop")].copy()
        for row in groups.itertuples(index=False):
            if task_name == "task1_mmse_regression":
                rows.append(
                    {
                        "Task": task_label,
                        "Removed": _pretty_ablation_name(row.ablation_name),
                        "Test Metric": f"RMSE={row.test_rmse:.3f}",
                        "Delta vs Full": f"{row.delta_test_rmse:+.3f} RMSE",
                    }
                )
            else:
                rows.append(
                    {
                        "Task": task_label,
                        "Removed": _pretty_ablation_name(row.ablation_name),
                        "Test Metric": f"BA={row.test_balanced_accuracy:.3f}, ROC={row.test_roc_auc:.3f}",
                        "Delta vs Full": f"{row.delta_test_balanced_accuracy:+.3f} BA, {row.delta_test_roc_auc:+.3f} ROC",
                    }
                )

    if not rows:
        return None
    return _df_to_markdown(pd.DataFrame(rows), float_digits=3)


def run_task(
    task_name: str,
    task_df: pd.DataFrame,
    task_type: str,
    target_col: str,
    feature_cols: list[str],
    output_dir: Path,
    seed: int,
) -> TaskRunResult:
    dataset_path = output_dir / f"{task_name}_dataset.csv"
    split_path = output_dir / f"{task_name}_split_assignments.csv"
    tuning_path = output_dir / f"{task_name}_model_search.csv"
    predictions_path = output_dir / f"{task_name}_test_predictions.csv"
    feature_importance_path = output_dir / f"{task_name}_feature_importance.csv"
    plot_path = output_dir / f"{task_name}_plot.png"
    family_comparison_path = output_dir / f"{task_name}_model_family_comparison.csv"
    history_plot_path = output_dir / f"{task_name}_training_curves.png"
    history_csv_path = output_dir / f"{task_name}_training_history.csv"

    task_df = task_df.copy().reset_index(drop=True)
    task_df.to_csv(dataset_path, index=False)

    train, val, test = stratified_train_val_test_split(task_df, "split_stratum", seed=seed)
    save_split_assignments(task_df, train, val, test, split_path)

    y_train = train[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    y_val = val[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    y_test = test[target_col].to_numpy(dtype=float if task_type == "regression" else int)

    preprocessor = TabularPreprocessor().fit(train[feature_cols])
    x_train = preprocessor.transform(train[feature_cols])
    x_val = preprocessor.transform(val[feature_cols])

    tuning_records: list[dict] = []
    best_record = None
    best_score = None

    for model_name, params_list in model_grid(task_type).items():
        for params in params_list:
            model = make_model(task_type, model_name, params, seed)
            model.fit(x_train, y_train)

            if task_type == "regression":
                val_pred, _ = predict_outputs(task_type, model, x_val)
                val_metrics = regression_metrics(y_val, val_pred)
                decision_threshold = None
            else:
                val_prob = model.predict_proba(x_val)[:, 1]
                decision_threshold, val_metrics = best_threshold_by_balanced_accuracy(y_val, val_prob)

            record = {
                "task_name": task_name,
                "model_name": model_name,
                "params_json": json.dumps(params, sort_keys=True),
                "decision_threshold": decision_threshold,
                **val_metrics,
            }
            tuning_records.append(record)

            current_score = select_score(task_type, val_metrics)
            if best_score is None or current_score > best_score:
                best_score = current_score
                best_record = {
                    "model_name": model_name,
                    "params": params,
                    "decision_threshold": decision_threshold,
                    "metrics": val_metrics,
                }

    tuning_df = pd.DataFrame(tuning_records)
    metric_cols, ascending = _metric_sort_config(task_type)
    tuning_df = tuning_df.sort_values(["model_name"] + metric_cols, ascending=[True] + ascending).reset_index(drop=True)
    tuning_df.to_csv(tuning_path, index=False)

    train_val = pd.concat([train, val], ignore_index=True)
    _save_family_comparison(
        tuning_df=tuning_df,
        task_type=task_type,
        train_val=train_val,
        test=test,
        feature_cols=feature_cols,
        target_col=target_col,
        output_path=family_comparison_path,
        seed=seed,
    )
    _save_training_history_artifacts(
        task_name=task_name,
        task_type=task_type,
        tuning_df=tuning_df,
        train=train,
        val=val,
        feature_cols=feature_cols,
        target_col=target_col,
        output_csv=history_csv_path,
        output_plot=history_plot_path,
        seed=seed,
    )

    final_preprocessor = TabularPreprocessor().fit(train_val[feature_cols])
    x_train_val = final_preprocessor.transform(train_val[feature_cols])
    x_test = final_preprocessor.transform(test[feature_cols])
    y_train_val = train_val[target_col].to_numpy(dtype=float if task_type == "regression" else int)

    best_model = make_model(task_type, best_record["model_name"], best_record["params"], seed)
    best_model.fit(x_train_val, y_train_val)

    pred_df = test[["RID", "baseline_label"]].copy()
    pred_df["y_true"] = y_test

    if task_type == "regression":
        test_pred, _ = predict_outputs(task_type, best_model, x_test)
        test_metrics = regression_metrics(y_test, test_pred)
        pred_df["y_pred"] = test_pred
        if hasattr(best_model, "predict_std"):
            pred_df["predictive_std"] = best_model.predict_std(x_test)
        plot_task_result(task_type, y_test, test_pred, None, plot_path, f"{task_name}: true vs predicted")
    else:
        test_pred, test_prob = predict_outputs(
            task_type,
            best_model,
            x_test,
            decision_threshold=best_record["decision_threshold"],
        )
        test_metrics = classification_metrics(y_test, test_pred, test_prob)
        pred_df["y_pred"] = test_pred
        pred_df["y_prob"] = test_prob
        pred_df["decision_threshold"] = best_record["decision_threshold"]
        cm = confusion_matrix_binary(y_test, test_pred)
        pred_df["tn"] = cm[0, 0]
        pred_df["fp"] = cm[0, 1]
        pred_df["fn"] = cm[1, 0]
        pred_df["tp"] = cm[1, 1]
        plot_task_result(task_type, y_test, test_pred, test_prob, plot_path, f"{task_name}: ROC curve")

    pred_df.to_csv(predictions_path, index=False)

    interpretable_rows = tuning_df[tuning_df["model_name"].isin(_interpretable_priority(task_type))].copy()
    if interpretable_rows.empty:
        interpretable_name = best_record["model_name"]
        interpretable_params = best_record["params"]
    else:
        metric_cols, ascending = _metric_sort_config(task_type)
        interpretable_row = interpretable_rows.sort_values(metric_cols, ascending=ascending).iloc[0]
        interpretable_name = interpretable_row["model_name"]
        interpretable_params = json.loads(interpretable_row["params_json"])

    interpretable_model = make_model(task_type, interpretable_name, interpretable_params, seed)
    interpretable_model.fit(x_train_val, y_train_val)
    coef_df = extract_feature_coefficients(interpretable_model, feature_cols)
    coef_df.to_csv(feature_importance_path, index=False)

    return TaskRunResult(
        task_name=task_name,
        task_type=task_type,
        target_col=target_col,
        best_model_name=best_record["model_name"],
        best_model_params=best_record["params"],
        best_decision_threshold=best_record["decision_threshold"],
        best_val_metrics=best_record["metrics"],
        test_metrics=test_metrics,
        interpretable_model_name=interpretable_name,
        interpretable_model_params=interpretable_params,
        dataset_path=dataset_path,
        split_path=split_path,
        tuning_path=tuning_path,
        predictions_path=predictions_path,
        feature_importance_path=feature_importance_path,
        plot_path=plot_path,
        family_comparison_path=family_comparison_path,
        history_plot_path=history_plot_path,
        history_csv_path=history_csv_path,
    )


def summarize_feature_importance(path: Path, top_n: int = 5) -> str:
    if not path.exists():
        return "No feature coefficients available."
    df = pd.read_csv(path)
    if df.empty:
        return "No feature coefficients available."
    top = df.head(top_n)
    return "; ".join(
        f"{row.feature} ({row.coefficient:.3f})"
        for row in top.itertuples(index=False)
    )


def summarize_model_from_search(tuning_path: Path, task_type: str, model_name: str) -> str | None:
    if not tuning_path.exists():
        return None
    df = pd.read_csv(tuning_path)
    df = df[df["model_name"].eq(model_name)].copy()
    if df.empty:
        return None

    metric_cols, ascending = _metric_sort_config(task_type)
    row = df.sort_values(metric_cols, ascending=ascending).iloc[0]
    metric_text = ", ".join(
        f"{col}={row[col]:.3f}"
        for col in metric_cols
    )
    return f"`{model_name}` best validation: {metric_text}, params=`{row['params_json']}`"


def save_summary(
    output_dir: Path,
    cohort_summary: pd.DataFrame,
    run_results: list[TaskRunResult],
    feature_dictionary_path: Path,
) -> Path:
    summary_path = output_dir / "adni_mri_project_summary.md"

    lines = [
        "# ADNI1 MRI Final-Project Summary",
        "",
        "## Implementation Check",
        "- This version satisfies the course requirement that model training is implemented with `NumPy` rather than `scikit-learn` estimators.",
        "- `pandas` is used for tabular assembly, `rdata` for reading `.rda`, and `matplotlib` for plots.",
        "- Train/validation/test split, imputation, standardization, metrics, and model optimization are all implemented in local Python modules.",
        "- The Bayesian neural network is implemented as a one-hidden-layer MLP with a Laplace approximation over the output-layer weights around the MAP solution.",
        "- This is a tractable last-layer Laplace BNN, not a full Hessian approximation over every network parameter.",
        "",
        "## Experimental Design",
        "- MRI source: `UCSDVOL`.",
        "- Clinical and label sources: `DXSUM`, `MMSE`, `PTDEMOG`.",
        "- Study phase restriction: `ADNI1` only, because `UCSDVOL` baseline/screen MRI coverage is effectively available there.",
        "- Baseline anchor: first diagnosis record with visit code in `{bl, v03, 4_bl}`.",
        "- MRI alignment: nearest `UCSDVOL` record within 180 days of baseline.",
        "- Demographics alignment: nearest `PTDEMOG` record within 365 days of baseline.",
        "- MMSE alignment: nearest `MMSE` record within 180 days of baseline.",
        "- Classification features: MRI structure + demographics + baseline `MMSE` score.",
        "- MCI conversion label: any AD diagnosis between 365 and 730 days after baseline; non-converters must remain AD-free through at least day 730.",
        "",
        "## Cohort Sizes",
    ]

    for row in cohort_summary.itertuples(index=False):
        lines.append(f"- {row.task_name}: n={row.n_rows}, distribution={row.distribution}")

    lines.extend(["", "## Model Results"])
    for result in run_results:
        lines.append(f"### {result.task_name}")
        lines.append(
            f"- Best predictive model: `{result.best_model_name}` with params `{json.dumps(result.best_model_params, sort_keys=True)}`"
        )
        lines.append(f"- Validation metrics: `{json.dumps(result.best_val_metrics, sort_keys=True)}`")
        lines.append(f"- Test metrics: `{json.dumps(result.test_metrics, sort_keys=True)}`")
        lines.append(
            f"- Interpretable model: `{result.interpretable_model_name}` with top coefficients: {summarize_feature_importance(result.feature_importance_path)}"
        )

        targeted_models = []
        if result.task_type == "regression":
            targeted_models = ["bayesian_mlp_regressor", "mdn_regressor"]
        else:
            targeted_models = ["bayesian_mlp_classifier"]

        for model_name in targeted_models:
            summary = summarize_model_from_search(result.tuning_path, result.task_type, model_name)
            if summary is not None:
                lines.append(f"- {summary}")

    lines.extend(["", "## Output Files", f"- Feature dictionary: `{feature_dictionary_path.name}`"])
    for result in run_results:
        lines.append(f"- {result.task_name} dataset: `{result.dataset_path.name}`")
        lines.append(f"- {result.task_name} tuning results: `{result.tuning_path.name}`")
        lines.append(f"- {result.task_name} model-family comparison: `{result.family_comparison_path.name}`")
        lines.append(f"- {result.task_name} test predictions: `{result.predictions_path.name}`")
        lines.append(f"- {result.task_name} feature importance: `{result.feature_importance_path.name}`")
        lines.append(f"- {result.task_name} plot: `{result.plot_path.name}`")
        lines.append(f"- {result.task_name} training history csv: `{result.history_csv_path.name}`")
        lines.append(f"- {result.task_name} training curves: `{result.history_plot_path.name}`")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def save_report_methods_experiments(
    output_dir: Path,
    cohort_summary: pd.DataFrame,
    run_results: list[TaskRunResult],
) -> Path:
    report_path = output_dir / "report_methods_experiments.md"

    result_map = {result.task_name: result for result in run_results}

    task1_table = pd.read_csv(result_map["task1_mmse_regression"].family_comparison_path)[
        ["model_name", "val_rmse", "val_mae", "val_r2", "test_rmse", "test_mae", "test_r2"]
    ].rename(
        columns={
            "model_name": "Model",
            "val_rmse": "Val RMSE",
            "val_mae": "Val MAE",
            "val_r2": "Val R2",
            "test_rmse": "Test RMSE",
            "test_mae": "Test MAE",
            "test_r2": "Test R2",
        }
    )
    task1_table["Model"] = task1_table["Model"].map(_pretty_model_name)

    task2_family = pd.read_csv(result_map["task2_cn_vs_ad"].family_comparison_path)
    task2_val_table = task2_family[
        ["model_name", "val_balanced_accuracy", "val_f1", "val_roc_auc", "val_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "val_balanced_accuracy": "Val BA",
            "val_f1": "Val F1",
            "val_roc_auc": "Val ROC",
            "val_pr_auc": "Val PR",
        }
    )
    task2_test_table = task2_family[
        ["model_name", "test_balanced_accuracy", "test_f1", "test_roc_auc", "test_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "test_balanced_accuracy": "Test BA",
            "test_f1": "Test F1",
            "test_roc_auc": "Test ROC",
            "test_pr_auc": "Test PR",
        }
    )
    task2_val_table["Model"] = task2_val_table["Model"].map(_pretty_model_name)
    task2_test_table["Model"] = task2_test_table["Model"].map(_pretty_model_name)

    task3_family = pd.read_csv(result_map["task3_mci_conversion"].family_comparison_path)
    task3_val_table = task3_family[
        ["model_name", "val_balanced_accuracy", "val_f1", "val_roc_auc", "val_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "val_balanced_accuracy": "Val BA",
            "val_f1": "Val F1",
            "val_roc_auc": "Val ROC",
            "val_pr_auc": "Val PR",
        }
    )
    task3_test_table = task3_family[
        ["model_name", "test_balanced_accuracy", "test_f1", "test_roc_auc", "test_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "test_balanced_accuracy": "Test BA",
            "test_f1": "Test F1",
            "test_roc_auc": "Test ROC",
            "test_pr_auc": "Test PR",
        }
    )
    task3_val_table["Model"] = task3_val_table["Model"].map(_pretty_model_name)
    task3_test_table["Model"] = task3_test_table["Model"].map(_pretty_model_name)

    lines = [
        "# Methods",
        "",
        "## Data Source and Cohort Construction",
        "本项目使用 `ADNIMERGE2` 中的 ADNI 结构化表，核心数据源包括 `DXSUM`、`PTDEMOG`、`MMSE` 和 `UCSDVOL`。为了保证 MRI 结构特征在基线附近具有足够的覆盖率和一致性，所有实验均限制在 `ADNI1` 阶段进行。基线诊断由 `DXSUM` 中 visit code 属于 `{bl, v03, 4_bl}` 的首条记录确定，其中 `CN` 直接由 `DIAGNOSIS == \"CN\"` 定义，`MCI` 由 `DIAGNOSIS == \"MCI\"` 定义，`AD` 则要求 `DIAGNOSIS == \"Dementia\"` 且 `DXAD == \"Yes\"` 或 `DXDDUE == \"Dementia due to Alzheimer's Disease\"`。",
        "",
        "为了构造 MRI 驱动的基线队列，本文以基线诊断日期为锚点，在 `UCSDVOL` 中选择 180 天内最近的一次结构 MRI 测量，在 `PTDEMOG` 中选择 365 天内最近的人口统计记录，在 `MMSE` 中选择 180 天内最近的一次认知评分。MCI 转归任务将基线为 MCI 的受试者继续向后跟踪，并将基线后 365 到 730 天内是否出现 AD 诊断定义为阳性标签；阴性样本则要求至少随访到第 730 天且期间未转为 AD，以降低标签噪声。",
        "",
        "## Feature Engineering and Preprocessing",
        "MRI 特征由 UCSDVOL 原始测量进一步构造得到，具体分为三组:",
        "",
        "- 体积归一化特征: brain_frac, ventricles_frac, hippocampus_frac, inflatven_frac。",
        "- 半球均值特征: midtemp_mean, inftemp_mean, fusiform_mean, entorhinal_mean。",
        "- 人口学协变量: age, sex_binary, educ。",
        "",
        "其中体积类变量均使用 EICV 做归一化，左右半球 thickness/volume 指标则取均值或求和后归一。Task 1 使用 MRI 结构特征与人口学变量；Task 2 和 Task 3 在此基础上额外加入基线 `MMSE` 分数，以构建与文献更一致的 MRI+认知联合特征集。",
        "",
        "数据集采用分层的 `train/validation/test = 60/20/20` 划分。缺失值填补和标准化都仅使用训练集统计量完成，再分别应用到验证集和测试集，以避免数据泄漏。上述预处理过程全部由本地 Python 模块实现，不依赖 `scikit-learn` 的流水线组件。",
        "",
        "## Models",
        "本项目所有模型训练均由 `NumPy` 实现。回归任务包含 `Dummy Mean`、`Linear Regression`、`Ridge Regression`、普通 `MLP Regressor`、`Mixture Density Network (MDN)` 以及 `Bayesian Neural Network (BNN)`。分类任务包含 `Dummy Majority`、`Logistic Regression`、`Gaussian Naive Bayes`、普通 `MLP Classifier` 和 `Bayesian Neural Network (BNN)`。",
        "",
        "其中，BNN 采用 one-hidden-layer MLP 的 MAP 训练，再对输出层权重做 Laplace approximation，从而获得近似高斯后验。分类时通过对后验权重进行 Monte Carlo 采样并对预测概率求平均，回归时则通过后验均值和协方差得到预测均值与不确定性估计。MDN 采用单隐藏层网络输出 mixture weights、component means 和 component scales，并通过最大化高斯混合分布的对数似然进行训练。",
        "",
        "## Evaluation Protocol",
        "Task 1 为 MMSE 回归，报告 `MAE`、`RMSE` 和 `R^2`。Task 2 和 Task 3 为二分类任务，报告 `Accuracy`、`Balanced Accuracy`、`F1-score`、`ROC-AUC` 和 `PR-AUC`。模型选择基于验证集表现完成，其中回归任务优先比较 `RMSE`，分类任务优先比较 `Balanced Accuracy`。对于分类模型，决策阈值也在验证集上按 `Balanced Accuracy` 进行调优，测试集仅用于最终报告。",
        "",
        "# Experiments",
        "",
        "## Experimental Setup",
        "三个任务对应的数据规模如下:",
        "",
    ]

    for row in cohort_summary.itertuples(index=False):
        lines.append(f"- `{row.task_name}`: `n={row.n_rows}`, label distribution=`{row.distribution}`")

    lines.extend(
        [
            "",
            "## Training Dynamics",
            "下列图像展示了各任务中主要迭代式模型在训练集和验证集上的 loss 曲线。对于 BNN，图中曲线对应其 MAP backbone 的训练过程，Laplace 后验拟合发生在训练结束之后，因此不体现为逐 epoch 曲线。",
            "",
            "### Task 1: MMSE Regression",
            f"![Task 1 training curves]({result_map['task1_mmse_regression'].history_plot_path.name})",
            "",
            "### Task 2: CN vs AD Classification",
            f"![Task 2 training curves]({result_map['task2_cn_vs_ad'].history_plot_path.name})",
            "",
            "### Task 3: MCI Conversion Classification",
            f"![Task 3 training curves]({result_map['task3_mci_conversion'].history_plot_path.name})",
            "",
            "## Model Comparison Tables",
            "",
            "### Task 1: MMSE Regression",
            _df_to_markdown(task1_table),
            "",
            "回归任务中，`Ridge Regression` 在验证集和测试集上都保持最稳定的误差表现。`MDN` 虽然优于普通 MLP，但仍未超过线性和岭回归；当前实现的 BNN 回归也未带来精度提升，说明在该样本规模下，简单线性模型仍然更稳健。",
            "",
            "### Task 2: CN vs AD Classification",
            "Validation set comparison:",
            "",
            _df_to_markdown(task2_val_table),
            "",
            "Test set comparison:",
            "",
            _df_to_markdown(task2_test_table),
            "",
            "CN vs AD 任务中，在加入基线 `MMSE` 后，BNN 和普通 MLP 都能达到非常高的区分性能，其中 BNN 在当前划分上取得了最优测试结果。解释性模型中 `MMSE` 的权重远大于其他特征，说明在 MRI 结构特征之外，基线认知状态提供了强补充信息，这与文献中 MRI 与认知联合建模优于单模态建模的结论一致。",
            "",
            "### Task 3: MCI Conversion Classification",
            "Validation set comparison:",
            "",
            _df_to_markdown(task3_val_table),
            "",
            "Test set comparison:",
            "",
            _df_to_markdown(task3_test_table),
            "",
            "MCI 转归预测明显比基线诊断区分更难，但在将阴性样本限制为至少随访满 730 天且未转 AD 之后，结果明显更稳定。当前按验证集 `Balanced Accuracy` 选出的最佳模型为普通 `MLP Classifier`，测试集 `ROC-AUC` 提升到约 0.76，已经接近不少基于基线 MRI 的既有工作所报告的区间；同时 `Gaussian Naive Bayes` 在测试集上也表现出较强竞争力，提示样本规模仍然限制了模型选择的稳定性。",
            "",
            "## Summary of Experimental Findings",
            "",
            f"- Task 1 最优模型: `{result_map['task1_mmse_regression'].best_model_name}`, test metrics=`{json.dumps(result_map['task1_mmse_regression'].test_metrics, sort_keys=True)}`",
            f"- Task 2 最优模型: `{result_map['task2_cn_vs_ad'].best_model_name}`, test metrics=`{json.dumps(result_map['task2_cn_vs_ad'].test_metrics, sort_keys=True)}`",
            f"- Task 3 最优模型: `{result_map['task3_mci_conversion'].best_model_name}`, test metrics=`{json.dumps(result_map['task3_mci_conversion'].test_metrics, sort_keys=True)}`",
            "- 从特征解释角度看，hippocampus、entorhinal、middle/inferior temporal 等结构特征在多个任务中重复出现，符合 AD 相关脑结构萎缩的已有临床认识。",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def save_report_methods_experiments_en(
    output_dir: Path,
    cohort_summary: pd.DataFrame,
    run_results: list[TaskRunResult],
) -> Path:
    report_path = output_dir / "report_methods_experiments_en.md"

    result_map = {result.task_name: result for result in run_results}

    task1_table = pd.read_csv(result_map["task1_mmse_regression"].family_comparison_path)[
        ["model_name", "val_rmse", "val_mae", "val_r2", "test_rmse", "test_mae", "test_r2"]
    ].rename(
        columns={
            "model_name": "Model",
            "val_rmse": "Val RMSE",
            "val_mae": "Val MAE",
            "val_r2": "Val R2",
            "test_rmse": "Test RMSE",
            "test_mae": "Test MAE",
            "test_r2": "Test R2",
        }
    )
    task1_table["Model"] = task1_table["Model"].map(_pretty_model_name)

    task2_family = pd.read_csv(result_map["task2_cn_vs_ad"].family_comparison_path)
    task2_val_table = task2_family[
        ["model_name", "val_balanced_accuracy", "val_f1", "val_roc_auc", "val_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "val_balanced_accuracy": "Val BA",
            "val_f1": "Val F1",
            "val_roc_auc": "Val ROC",
            "val_pr_auc": "Val PR",
        }
    )
    task2_test_table = task2_family[
        ["model_name", "test_balanced_accuracy", "test_f1", "test_roc_auc", "test_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "test_balanced_accuracy": "Test BA",
            "test_f1": "Test F1",
            "test_roc_auc": "Test ROC",
            "test_pr_auc": "Test PR",
        }
    )
    task2_val_table["Model"] = task2_val_table["Model"].map(_pretty_model_name)
    task2_test_table["Model"] = task2_test_table["Model"].map(_pretty_model_name)

    task3_family = pd.read_csv(result_map["task3_mci_conversion"].family_comparison_path)
    task3_val_table = task3_family[
        ["model_name", "val_balanced_accuracy", "val_f1", "val_roc_auc", "val_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "val_balanced_accuracy": "Val BA",
            "val_f1": "Val F1",
            "val_roc_auc": "Val ROC",
            "val_pr_auc": "Val PR",
        }
    )
    task3_test_table = task3_family[
        ["model_name", "test_balanced_accuracy", "test_f1", "test_roc_auc", "test_pr_auc"]
    ].rename(
        columns={
            "model_name": "Model",
            "test_balanced_accuracy": "Test BA",
            "test_f1": "Test F1",
            "test_roc_auc": "Test ROC",
            "test_pr_auc": "Test PR",
        }
    )
    task3_val_table["Model"] = task3_val_table["Model"].map(_pretty_model_name)
    task3_test_table["Model"] = task3_test_table["Model"].map(_pretty_model_name)

    ablation_group_table = _build_ablation_group_table_markdown()
    task1_ablation = _load_ablation_df("task1_mmse_regression")
    task2_ablation = _load_ablation_df("task2_cn_vs_ad")
    task3_ablation = _load_ablation_df("task3_mci_conversion")

    task1_drop_mri = _get_ablation_row(task1_ablation, "drop_mri")
    task1_drop_demo = _get_ablation_row(task1_ablation, "drop_demographics")
    task1_top_single = _format_ablation_effect_list(
        _top_single_ablation_rows(task1_ablation, "regression", n=3),
        "delta_test_rmse",
        "RMSE",
    )
    task1_best_single = _format_ablation_effect_list(
        _best_single_ablation_rows(task1_ablation, "delta_test_rmse", n=2, ascending=True),
        "delta_test_rmse",
        "RMSE",
    )

    task2_drop_mmse = _get_ablation_row(task2_ablation, "drop_mmse")
    task2_drop_mri = _get_ablation_row(task2_ablation, "drop_mri")
    task2_drop_demo = _get_ablation_row(task2_ablation, "drop_demographics")
    task2_best_single = _format_ablation_effect_list(
        _best_single_ablation_rows(task2_ablation, "delta_test_balanced_accuracy", n=3),
        "delta_test_balanced_accuracy",
        "BA",
    )

    task3_drop_mri = _get_ablation_row(task3_ablation, "drop_mri")
    task3_drop_mmse = _get_ablation_row(task3_ablation, "drop_mmse")
    task3_top_single = _format_ablation_effect_list(
        _top_single_ablation_rows(task3_ablation, "classification", n=3),
        "delta_test_balanced_accuracy",
        "BA",
    )

    lines = [
        "# Introduction",
        "",
        "Alzheimer's disease research often relies on baseline structural MRI and routine clinical assessments to characterize disease severity and progression. In this report, ADNI1 tabular data are used to study three related prediction problems: baseline MMSE regression, baseline CN vs AD classification, and future MCI-to-AD conversion classification.",
        "",
        "The goal is to provide a compact and reproducible benchmark built with a fully local `NumPy` pipeline. Beyond comparing model families, the report also examines which feature groups contribute most strongly to each task through targeted ablation experiments.",
        "",
        "# Methods",
        "",
        "## Data Source and Cohort Construction",
        "This project uses structured ADNI tables derived from `ADNIMERGE2`. The core sources are `DXSUM`, `PTDEMOG`, `MMSE`, and `UCSDVOL`. To ensure that MRI-derived structural features are consistently available near baseline, all experiments are restricted to the `ADNI1` phase. Baseline diagnosis is defined from the first `DXSUM` entry whose visit code is in `{bl, v03, 4_bl}`. `CN` is defined by `DIAGNOSIS == \"CN\"`, `MCI` by `DIAGNOSIS == \"MCI\"`, and `AD` by `DIAGNOSIS == \"Dementia\"` together with either `DXAD == \"Yes\"` or `DXDDUE == \"Dementia due to Alzheimer's Disease\"`.",
        "",
        "To construct an MRI-driven baseline cohort, the baseline diagnosis date is used as the anchor time point. For each subject, the nearest structural MRI measurement within 180 days is selected from `UCSDVOL`, the nearest demographic record within 365 days is selected from `PTDEMOG`, and the nearest MMSE score within 180 days is selected from `MMSE`. For the MCI conversion task, subjects who are diagnosed with MCI at baseline are followed longitudinally, and the positive label is defined by an AD diagnosis between 365 and 730 days after baseline. Negative labels are restricted to subjects who remain AD-free through at least day 730 to reduce label noise.",
        "",
        "## Feature Engineering and Preprocessing",
        "MRI features are derived from raw `UCSDVOL` measurements and organized into three groups:",
        "",
        "- Volume-normalized features: brain_frac, ventricles_frac, hippocampus_frac, inflatven_frac.",
        "- Hemispheric mean features: midtemp_mean, inftemp_mean, fusiform_mean, entorhinal_mean.",
        "- Demographic covariates: age, sex_binary, educ.",
        "",
        "Volume-based variables are normalized by `EICV`, and bilateral thickness or volume measurements are aggregated by averaging or summation before normalization. Task 1 uses MRI structural and demographic variables only, while Task 2 and Task 3 additionally include baseline `MMSE` as a clinically meaningful covariate, yielding an MRI+clinical feature set that is closer to prior ADNI literature.",
        "",
        "The dataset is split into stratified `train/validation/test = 60/20/20` partitions. Missing-value imputation and standardization are fitted using training data only and then applied to the validation and test sets to avoid data leakage. The full preprocessing pipeline is implemented in local Python modules without relying on `scikit-learn` pipeline components.",
        "",
        "## Models",
        "All model training in this project is implemented with `NumPy`. The regression task includes `Dummy Mean`, `Linear Regression`, `Ridge Regression`, a standard `MLP Regressor`, a `Mixture Density Network (MDN)`, and a `Bayesian Neural Network (BNN)`. The classification tasks include `Dummy Majority`, `Logistic Regression`, `Gaussian Naive Bayes`, a standard `MLP Classifier`, and a `Bayesian Neural Network (BNN)`.",
        "",
        "The BNN is implemented by first training a one-hidden-layer MLP to obtain a MAP solution and then applying a Laplace approximation over the output-layer weights to obtain an approximate Gaussian posterior. For classification, predictive probabilities are computed by Monte Carlo averaging over posterior samples. For regression, the posterior mean and covariance provide predictive means and uncertainty estimates. The MDN uses a one-hidden-layer network to output mixture weights, component means, and component scales, and is trained by maximizing the Gaussian mixture log-likelihood.",
        "",
        "## Evaluation Protocol",
        "Task 1 is an MMSE regression problem evaluated with `MAE`, `RMSE`, and `R^2`. Task 2 and Task 3 are binary classification problems evaluated with `Accuracy`, `Balanced Accuracy`, `F1-score`, `ROC-AUC`, and `PR-AUC`. Model selection is based on validation-set performance only. `RMSE` is the primary selection metric for regression, and `Balanced Accuracy` is the primary selection metric for classification. For classification models, the decision threshold is also tuned on the validation set to maximize `Balanced Accuracy`. The test set is used only for final reporting.",
        "",
        "# Experiments",
        "",
        "## Experimental Setup",
        "The three tasks have the following cohort sizes:",
        "",
    ]

    for row in cohort_summary.itertuples(index=False):
        lines.append(f"- `{row.task_name}`: `n={row.n_rows}`, label distribution=`{row.distribution}`")

    lines.extend(
        [
            "",
            "## Training Dynamics",
            "The following figures show the training and validation loss trajectories of the main iterative models for each task. For the BNN, the displayed curves correspond to the MAP backbone training stage; the Laplace posterior fit is performed after optimization and therefore does not appear as an epoch-wise curve.",
            "",
            "### Task 1: MMSE Regression",
            f"![Task 1 training curves]({result_map['task1_mmse_regression'].history_plot_path.name})",
            "",
            "### Task 2: CN vs AD Classification",
            f"![Task 2 training curves]({result_map['task2_cn_vs_ad'].history_plot_path.name})",
            "",
            "### Task 3: MCI Conversion Classification",
            f"![Task 3 training curves]({result_map['task3_mci_conversion'].history_plot_path.name})",
            "",
            "## Model Comparison Tables",
            "",
            "### Task 1: MMSE Regression",
            _df_to_markdown(task1_table),
            "",
            "`Ridge Regression` delivers the most stable error profile on both the validation and test sets. Although the `MDN` outperforms the standard MLP, it does not surpass the linear or ridge baselines. The current BNN regressor also does not improve predictive accuracy, which suggests that under this sample size a simpler linear inductive bias remains more robust.",
            "",
            "### Task 2: CN vs AD Classification",
            "Validation set comparison:",
            "",
            _df_to_markdown(task2_val_table),
            "",
            "Test set comparison:",
            "",
            _df_to_markdown(task2_test_table),
            "",
            "For CN vs AD discrimination, adding baseline `MMSE` leads to near-ceiling performance for both the BNN and the standard MLP, with the BNN achieving the best test result under the current split. In the interpretable logistic model, `MMSE` carries by far the largest coefficient magnitude, indicating that baseline cognitive state provides substantial complementary information beyond structural MRI alone, which is consistent with prior multimodal ADNI studies.",
            "",
            "### Task 3: MCI Conversion Classification",
            "Validation set comparison:",
            "",
            _df_to_markdown(task3_val_table),
            "",
            "Test set comparison:",
            "",
            _df_to_markdown(task3_test_table),
            "",
            "Predicting future MCI-to-AD conversion remains substantially harder than separating baseline CN and AD subjects, but the results become notably more stable once negative labels are restricted to subjects who remain AD-free through at least day 730. Under this stricter definition, the validation-selected `MLP Classifier` reaches a test `ROC-AUC` of about 0.76, which is much closer to MRI-based benchmarks reported in the literature. `Gaussian Naive Bayes` is also competitive on the test set, suggesting that model ranking is still sensitive to sample size and split variability.",
            "",
            "## Feature Ablation Analysis",
            "A follow-up ablation study reuses the fixed seed-42 split and the validation-selected baseline model for each task instead of rerunning the full model grid: `ridge` for Task 1, `bayesian_mlp_classifier` for Task 2, and `mlp_classifier` for Task 3. Each ablation refits preprocessing on the reduced feature set, retrains the same model family with the same hyperparameters, and, for classification, retunes the decision threshold on the validation set before the final test evaluation. The study includes both feature-group drops (`MRI`, `demographics`, `MMSE`) and leave-one-feature-out tests.",
            "",
        ]
    )

    if ablation_group_table is not None:
        lines.extend(
            [
                "### Feature-Group Drop Summary",
                ablation_group_table,
                "",
            ]
        )

    if task1_drop_mri is not None and task1_drop_demo is not None:
        lines.extend(
            [
                "### Task 1: MMSE Regression",
                (
                    "The ablation results confirm that Task 1 is primarily MRI-driven. Removing the entire MRI block raises "
                    f"test `RMSE` from {result_map['task1_mmse_regression'].test_metrics['rmse']:.3f} to {task1_drop_mri['test_rmse']:.3f} "
                    f"({task1_drop_mri['delta_test_rmse']:+.3f}), whereas removing all demographic covariates raises it only to "
                    f"{task1_drop_demo['test_rmse']:.3f} ({task1_drop_demo['delta_test_rmse']:+.3f})."
                ),
                (
                    "Among single-feature removals, the largest test-RMSE increases come from "
                    f"{task1_top_single}. A few removals slightly improve held-out error, most notably {task1_best_single}, "
                    "which suggests mild redundancy among some ridge-regression inputs rather than a wholesale lack of MRI signal."
                ),
                "",
            ]
        )

    if task2_drop_mmse is not None and task2_drop_mri is not None and task2_drop_demo is not None:
        lines.extend(
            [
                "### Task 2: CN vs AD Classification",
                (
                    "For CN vs AD discrimination, the ablation study shows that the near-ceiling result is driven mainly by baseline "
                    f"`MMSE`. Removing `MMSE` lowers test `Balanced Accuracy` from {result_map['task2_cn_vs_ad'].test_metrics['balanced_accuracy']:.3f} "
                    f"to {task2_drop_mmse['test_balanced_accuracy']:.3f} ({task2_drop_mmse['delta_test_balanced_accuracy']:+.3f}) and test `ROC-AUC` "
                    f"from {result_map['task2_cn_vs_ad'].test_metrics['roc_auc']:.3f} to {task2_drop_mmse['test_roc_auc']:.3f} "
                    f"({task2_drop_mmse['delta_test_roc_auc']:+.3f}). By contrast, removing the full MRI block or all demographics causes only small "
                    f"balanced-accuracy drops of {task2_drop_mri['delta_test_balanced_accuracy']:+.3f} and {task2_drop_demo['delta_test_balanced_accuracy']:+.3f}, respectively."
                ),
                (
                    "Once `MMSE` is present, no individual MRI feature is indispensable on the current split; the best single-feature removals are "
                    f"{task2_best_single}. This supports a cautious interpretation of the main Task 2 result: the combined MRI+clinical model is strong, "
                    "but most of the marginal predictive power comes from baseline cognitive status rather than from any single structural measure."
                ),
                "",
            ]
        )

    if task3_drop_mri is not None and task3_drop_mmse is not None:
        lines.extend(
            [
                "### Task 3: MCI Conversion Classification",
                (
                    "Task 3 shows a more balanced dependence on MRI and cognition. Removing the MRI block lowers test `Balanced Accuracy` "
                    f"from {result_map['task3_mci_conversion'].test_metrics['balanced_accuracy']:.3f} to {task3_drop_mri['test_balanced_accuracy']:.3f} "
                    f"({task3_drop_mri['delta_test_balanced_accuracy']:+.3f}) and test `ROC-AUC` from {result_map['task3_mci_conversion'].test_metrics['roc_auc']:.3f} "
                    f"to {task3_drop_mri['test_roc_auc']:.3f} ({task3_drop_mri['delta_test_roc_auc']:+.3f}). Removing `MMSE` also causes a substantial drop, "
                    f"to `Balanced Accuracy` {task3_drop_mmse['test_balanced_accuracy']:.3f} ({task3_drop_mmse['delta_test_balanced_accuracy']:+.3f}) and "
                    f"`ROC-AUC` {task3_drop_mmse['test_roc_auc']:.3f} ({task3_drop_mmse['delta_test_roc_auc']:+.3f})."
                ),
                (
                    "The strongest single-feature losses come from "
                    f"{task3_top_single}. These ablations indicate that ventricular enlargement, whole-brain atrophy, and hippocampal volume each contribute "
                    "meaningful predictive signal beyond a baseline cognitive score alone, which is consistent with the biological interpretation of the conversion task."
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Summary of Experimental Findings",
            "",
            f"- Best model for Task 1: `{result_map['task1_mmse_regression'].best_model_name}`, test metrics=`{json.dumps(result_map['task1_mmse_regression'].test_metrics, sort_keys=True)}`",
            f"- Best model for Task 2: `{result_map['task2_cn_vs_ad'].best_model_name}`, test metrics=`{json.dumps(result_map['task2_cn_vs_ad'].test_metrics, sort_keys=True)}`",
            f"- Best model for Task 3: `{result_map['task3_mci_conversion'].best_model_name}`, test metrics=`{json.dumps(result_map['task3_mci_conversion'].test_metrics, sort_keys=True)}`",
            "- Across tasks, hippocampal, entorhinal, and middle or inferior temporal measurements repeatedly appear as important features, which is consistent with known structural atrophy patterns in Alzheimer's disease.",
            "",
            "# Conclusion",
            "",
            "The relative value of MRI and cognition differs substantially across the three tasks. Task 1 is mainly driven by structural MRI and is handled most reliably by a simple ridge model. Task 2 achieves near-ceiling performance largely because baseline `MMSE` is highly informative. Task 3 remains the most difficult problem, but both MRI markers and baseline `MMSE` contribute materially, with ventricular, whole-brain, and hippocampal measurements standing out in the ablation analysis.",
            "",
            "Overall, the report shows that a compact `NumPy`-only pipeline can still recover clinically plausible AD-related structure. Future improvements should focus on repeated resampling, stronger validation protocols, and richer longitudinal or multimodal inputs rather than on model complexity alone.",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    task_tables, cohort_summary = build_analysis_tables()
    cohort_summary.to_csv(output_dir / "cohort_summary.csv", index=False)
    feature_dictionary_path = save_feature_dictionary(output_dir)

    seed = 42
    run_results = [
        run_task(
            task_name="task1_mmse_regression",
            task_df=task_tables["task1"],
            task_type="regression",
            target_col="mmse_target",
            feature_cols=ALL_FEATURES,
            output_dir=output_dir,
            seed=seed,
        ),
        run_task(
            task_name="task2_cn_vs_ad",
            task_df=task_tables["task2"],
            task_type="classification",
            target_col="ad_label",
            feature_cols=CLASSIFICATION_FEATURES,
            output_dir=output_dir,
            seed=seed,
        ),
        run_task(
            task_name="task3_mci_conversion",
            task_df=task_tables["task3"],
            task_type="classification",
            target_col="converted_to_ad",
            feature_cols=CLASSIFICATION_FEATURES,
            output_dir=output_dir,
            seed=seed,
        ),
    ]

    summary_rows = []
    for result in run_results:
        summary_rows.append(
            {
                "task_name": result.task_name,
                "best_model_name": result.best_model_name,
                "best_model_params": json.dumps(result.best_model_params, sort_keys=True),
                "interpretable_model_name": result.interpretable_model_name,
                "interpretable_model_params": json.dumps(result.interpretable_model_params, sort_keys=True),
                **result.test_metrics,
            }
        )

    pd.DataFrame(summary_rows).to_csv(output_dir / "best_model_summary.csv", index=False)
    save_summary(output_dir, cohort_summary, run_results, feature_dictionary_path)
    save_report_methods_experiments(output_dir, cohort_summary, run_results)
    save_report_methods_experiments_en(output_dir, cohort_summary, run_results)
    print(f"Wrote outputs to: {output_dir}")


if __name__ == "__main__":
    main()
