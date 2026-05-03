#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parents[1]
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from adni_data_utils import (  # noqa: E402
    ALL_FEATURES,
    CLASSIFICATION_FEATURES,
    DEMO_FEATURES,
    MRI_FEATURES,
    build_analysis_tables,
)
from adni_mri_project import best_threshold_by_balanced_accuracy, predict_outputs  # noqa: E402
from numpy_ml_utils import (  # noqa: E402
    TabularPreprocessor,
    classification_metrics,
    make_model,
    regression_metrics,
    stratified_train_val_test_split,
)


OUTPUT_DIR = Path(__file__).resolve().parent
SEED = 42


SELECTED_MODELS = {
    "task1_mmse_regression": {
        "task_key": "task1",
        "task_type": "regression",
        "target_col": "mmse_target",
        "feature_cols": ALL_FEATURES,
        "model_name": "ridge",
        "params": {"alpha": 100.0},
    },
    "task2_cn_vs_ad": {
        "task_key": "task2",
        "task_type": "classification",
        "target_col": "ad_label",
        "feature_cols": CLASSIFICATION_FEATURES,
        "model_name": "bayesian_mlp_classifier",
        "params": {
            "class_weight": None,
            "feature_l2": 1e-4,
            "hidden_size": 16,
            "learning_rate": 0.01,
            "max_iter": 2000,
            "mc_samples": 200,
            "posterior_alpha": 0.01,
        },
    },
    "task3_mci_conversion": {
        "task_key": "task3",
        "task_type": "classification",
        "target_col": "converted_to_ad",
        "feature_cols": CLASSIFICATION_FEATURES,
        "model_name": "mlp_classifier",
        "params": {
            "class_weight": "balanced",
            "hidden_size": 16,
            "l2": 1e-4,
            "learning_rate": 0.01,
            "max_iter": 2000,
        },
    },
}


@dataclass
class AblationConfig:
    task_name: str
    task_key: str
    task_type: str
    target_col: str
    feature_cols: list[str]
    model_name: str
    params: dict


def _group_definitions(feature_cols: list[str]) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    if any(feature in feature_cols for feature in MRI_FEATURES):
        groups.append(("drop_mri", [feature for feature in MRI_FEATURES if feature in feature_cols]))
    if any(feature in feature_cols for feature in DEMO_FEATURES):
        groups.append(("drop_demographics", [feature for feature in DEMO_FEATURES if feature in feature_cols]))
    if "mmse_score" in feature_cols:
        groups.append(("drop_mmse", ["mmse_score"]))
    return groups


def _evaluate_feature_subset(
    task_df: pd.DataFrame,
    task_type: str,
    target_col: str,
    feature_cols: list[str],
    model_name: str,
    params: dict,
    seed: int,
) -> dict[str, float | int | None]:
    train, val, test = stratified_train_val_test_split(task_df, "split_stratum", seed=seed)

    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train_val = pd.concat([train, val], ignore_index=True)

    preprocessor = TabularPreprocessor().fit(train[feature_cols])
    x_train = preprocessor.transform(train[feature_cols])
    x_val = preprocessor.transform(val[feature_cols])
    y_train = train[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    y_val = val[target_col].to_numpy(dtype=float if task_type == "regression" else int)

    val_model = make_model(task_type, model_name, params, seed)
    val_model.fit(x_train, y_train)

    if task_type == "regression":
        val_pred, _ = predict_outputs(task_type, val_model, x_val)
        val_metrics = regression_metrics(y_val, val_pred)
        decision_threshold = None
    else:
        val_prob = val_model.predict_proba(x_val)[:, 1]
        decision_threshold, val_metrics = best_threshold_by_balanced_accuracy(y_val, val_prob)

    final_preprocessor = TabularPreprocessor().fit(train_val[feature_cols])
    x_train_val = final_preprocessor.transform(train_val[feature_cols])
    x_test = final_preprocessor.transform(test[feature_cols])
    y_train_val = train_val[target_col].to_numpy(dtype=float if task_type == "regression" else int)
    y_test = test[target_col].to_numpy(dtype=float if task_type == "regression" else int)

    final_model = make_model(task_type, model_name, params, seed)
    final_model.fit(x_train_val, y_train_val)

    if task_type == "regression":
        test_pred, _ = predict_outputs(task_type, final_model, x_test)
        test_metrics = regression_metrics(y_test, test_pred)
    else:
        test_pred, test_prob = predict_outputs(
            task_type,
            final_model,
            x_test,
            decision_threshold=0.5 if decision_threshold is None else decision_threshold,
        )
        test_metrics = classification_metrics(y_test, test_pred, test_prob)

    return {
        "n_features": len(feature_cols),
        "decision_threshold": decision_threshold,
        **{f"val_{key}": value for key, value in val_metrics.items()},
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }


def _delta_columns(task_type: str) -> list[str]:
    if task_type == "regression":
        return ["rmse", "mae", "r2"]
    return ["balanced_accuracy", "roc_auc", "pr_auc", "f1", "accuracy"]


def _add_delta_columns(df: pd.DataFrame, baseline_row: pd.Series, task_type: str) -> pd.DataFrame:
    out = df.copy()
    for metric_name in _delta_columns(task_type):
        out[f"delta_val_{metric_name}"] = out[f"val_{metric_name}"] - baseline_row[f"val_{metric_name}"]
        out[f"delta_test_{metric_name}"] = out[f"test_{metric_name}"] - baseline_row[f"test_{metric_name}"]
    return out


def _sort_ablation_rows(df: pd.DataFrame, task_type: str) -> pd.DataFrame:
    out = df.copy()
    if task_type == "regression":
        sort_key = out["delta_test_rmse"]
        out = out.assign(_sort_key=sort_key)
        out = out.sort_values(["kind", "_sort_key", "ablation_name"], ascending=[True, False, True])
    else:
        sort_key = -out["delta_test_balanced_accuracy"]
        out = out.assign(_sort_key=sort_key)
        out = out.sort_values(["kind", "_sort_key", "ablation_name"], ascending=[True, False, True])
    return out.drop(columns="_sort_key").reset_index(drop=True)


def run_task_ablation(config: AblationConfig, task_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rows: list[dict] = []

    baseline_metrics = _evaluate_feature_subset(
        task_df=task_df,
        task_type=config.task_type,
        target_col=config.target_col,
        feature_cols=config.feature_cols,
        model_name=config.model_name,
        params=config.params,
        seed=seed,
    )
    rows.append(
        {
            "task_name": config.task_name,
            "kind": "baseline",
            "ablation_name": "full_model",
            "removed_features": "",
            "retained_features": ",".join(config.feature_cols),
            "model_name": config.model_name,
            "params_json": json.dumps(config.params, sort_keys=True),
            **baseline_metrics,
        }
    )

    for ablation_name, removed_features in _group_definitions(config.feature_cols):
        retained_features = [feature for feature in config.feature_cols if feature not in removed_features]
        metrics = _evaluate_feature_subset(
            task_df=task_df,
            task_type=config.task_type,
            target_col=config.target_col,
            feature_cols=retained_features,
            model_name=config.model_name,
            params=config.params,
            seed=seed,
        )
        rows.append(
            {
                "task_name": config.task_name,
                "kind": "group_drop",
                "ablation_name": ablation_name,
                "removed_features": ",".join(removed_features),
                "retained_features": ",".join(retained_features),
                "model_name": config.model_name,
                "params_json": json.dumps(config.params, sort_keys=True),
                **metrics,
            }
        )

    for removed_feature in config.feature_cols:
        retained_features = [feature for feature in config.feature_cols if feature != removed_feature]
        metrics = _evaluate_feature_subset(
            task_df=task_df,
            task_type=config.task_type,
            target_col=config.target_col,
            feature_cols=retained_features,
            model_name=config.model_name,
            params=config.params,
            seed=seed,
        )
        rows.append(
            {
                "task_name": config.task_name,
                "kind": "single_drop",
                "ablation_name": f"drop_{removed_feature}",
                "removed_features": removed_feature,
                "retained_features": ",".join(retained_features),
                "model_name": config.model_name,
                "params_json": json.dumps(config.params, sort_keys=True),
                **metrics,
            }
        )

    df = pd.DataFrame(rows)
    baseline_row = df[df["kind"].eq("baseline")].iloc[0]
    df = _add_delta_columns(df, baseline_row, config.task_type)
    return _sort_ablation_rows(df, config.task_type)


def _top_ablation_summary(task_name: str, df: pd.DataFrame, task_type: str, top_n: int = 5) -> list[str]:
    subset = df[df["kind"].ne("baseline")].copy()
    if subset.empty:
        return [f"### {task_name}", "- No ablation rows were generated."]

    if task_type == "regression":
        subset = subset.sort_values("delta_test_rmse", ascending=False).head(top_n)
        lines = [f"### {task_name}", "- Largest test-RMSE increases after feature removal:"]
        for row in subset.itertuples(index=False):
            lines.append(
                f"- `{row.ablation_name}` removed `{row.removed_features}`: "
                f"delta_test_rmse={row.delta_test_rmse:.4f}, test_rmse={row.test_rmse:.4f}"
            )
        return lines

    subset = subset.sort_values("delta_test_balanced_accuracy", ascending=True).head(top_n)
    lines = [f"### {task_name}", "- Largest test balanced-accuracy drops after feature removal:"]
    for row in subset.itertuples(index=False):
        lines.append(
            f"- `{row.ablation_name}` removed `{row.removed_features}`: "
            f"delta_test_balanced_accuracy={row.delta_test_balanced_accuracy:.4f}, "
            f"test_balanced_accuracy={row.test_balanced_accuracy:.4f}, "
            f"delta_test_roc_auc={row.delta_test_roc_auc:.4f}"
        )
    return lines


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    task_tables, _ = build_analysis_tables()

    summary_lines = [
        "# ADNI Ablation Summary",
        "",
        "- This study reuses the existing NumPy-only training pipeline.",
        "- Each task is evaluated with a single necessary model rather than rerunning the full model grid.",
        "- Ablations include feature-group drop tests and leave-one-feature-out tests.",
        "",
    ]

    for task_name, raw_config in SELECTED_MODELS.items():
        config = AblationConfig(task_name=task_name, **raw_config)
        result_df = run_task_ablation(config, task_tables[config.task_key], seed=SEED)
        output_path = OUTPUT_DIR / f"{task_name}_ablation.csv"
        result_df.to_csv(output_path, index=False)
        summary_lines.extend(_top_ablation_summary(task_name, result_df, config.task_type))
        summary_lines.append("")

    summary_path = OUTPUT_DIR / "ablation_summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"Wrote ablation outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
