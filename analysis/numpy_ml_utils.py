from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


EPS = 1e-12


def _as_float_array(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=float)
    return np.asarray(x, dtype=float)


def sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def logsumexp(x: np.ndarray, axis: int = 1) -> np.ndarray:
    max_x = np.max(x, axis=axis, keepdims=True)
    stabilized = x - max_x
    return np.squeeze(max_x, axis=axis) + np.log(np.sum(np.exp(stabilized), axis=axis) + EPS)


def _binary_sample_weights(y: np.ndarray, class_weight: str | None) -> np.ndarray:
    weights = np.ones_like(y, dtype=float)
    if class_weight != "balanced":
        return weights

    n_total = len(y)
    n_pos = max(int(np.sum(y == 1)), 1)
    n_neg = max(int(np.sum(y == 0)), 1)
    pos_weight = n_total / (2.0 * n_pos)
    neg_weight = n_total / (2.0 * n_neg)
    weights[y == 1] = pos_weight
    weights[y == 0] = neg_weight
    weights /= np.mean(weights)
    return weights


def binary_cross_entropy_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_prob = np.clip(y_prob, EPS, 1.0 - EPS)
    loss = -(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    return float(np.mean(loss))


def mean_squared_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = y_true - y_pred
    return float(np.mean(diff * diff))


def _append_history(history: list[dict], step: int, train_loss: float, val_loss: float | None) -> None:
    row = {"step": int(step), "train_loss": float(train_loss)}
    if val_loss is not None:
        row["val_loss"] = float(val_loss)
    history.append(row)


def _adam_step(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step_idx: int,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1**step_idx)
    v_hat = v / (1.0 - beta2**step_idx)
    param = param - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
    return param, m, v


class TabularPreprocessor:
    def __init__(self) -> None:
        self.medians_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, x: pd.DataFrame | np.ndarray) -> "TabularPreprocessor":
        x_np = _as_float_array(x)
        medians = np.nanmedian(x_np, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        x_filled = np.where(np.isnan(x_np), medians, x_np)
        means = np.mean(x_filled, axis=0)
        stds = np.std(x_filled, axis=0)
        stds = np.where(stds < EPS, 1.0, stds)

        self.medians_ = medians
        self.means_ = means
        self.stds_ = stds
        return self

    def transform(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.medians_ is None or self.means_ is None or self.stds_ is None:
            raise ValueError("Preprocessor must be fitted before transform.")
        x_np = _as_float_array(x)
        x_filled = np.where(np.isnan(x_np), self.medians_, x_np)
        return (x_filled - self.means_) / self.stds_

    def fit_transform(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def _split_counts(n_items: int, test_size: float, val_size_within_train_val: float) -> tuple[int, int, int]:
    n_test = int(round(n_items * test_size))
    n_test = min(max(n_test, 1), n_items - 2)
    n_train_val = n_items - n_test
    n_val = int(round(n_train_val * val_size_within_train_val))
    n_val = min(max(n_val, 1), n_train_val - 1)
    n_train = n_items - n_test - n_val
    return n_train, n_val, n_test


def stratified_train_val_test_split(
    df: pd.DataFrame,
    stratify_col: str,
    seed: int,
    test_size: float = 0.20,
    val_size_within_train_val: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for _, group in df.groupby(stratify_col):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        n_train, n_val, _ = _split_counts(len(indices), test_size, val_size_within_train_val)
        train_indices.extend(indices[:n_train].tolist())
        val_indices.extend(indices[n_train : n_train + n_val].tolist())
        test_indices.extend(indices[n_train + n_val :].tolist())

    train = df.loc[sorted(train_indices)].reset_index(drop=True)
    val = df.loc[sorted(val_indices)].reset_index(drop=True)
    test = df.loc[sorted(test_indices)].reset_index(drop=True)
    return train, val, test


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_true - y_pred
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual * residual)))
    centered = y_true - np.mean(y_true)
    ss_tot = float(np.sum(centered * centered))
    ss_res = float(np.sum(residual * residual))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": float(r2)}


def confusion_matrix_binary(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def binary_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = y_true.astype(int)
    order = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    positives = max(int(np.sum(y_true_sorted == 1)), 1)
    negatives = max(int(np.sum(y_true_sorted == 0)), 1)

    distinct = np.where(np.diff(y_score_sorted))[0]
    threshold_indices = np.r_[distinct, y_true_sorted.size - 1]
    tps = np.cumsum(y_true_sorted == 1)[threshold_indices]
    fps = np.cumsum(y_true_sorted == 0)[threshold_indices]

    tpr = np.r_[0.0, tps / positives]
    fpr = np.r_[0.0, fps / negatives]
    thresholds = np.r_[np.inf, y_score_sorted[threshold_indices]]
    return fpr, tpr, thresholds


def binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = binary_roc_curve(y_true, y_score)
    return float(np.trapz(tpr, fpr))


def binary_precision_recall_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = y_true.astype(int)
    order = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    positives = max(int(np.sum(y_true_sorted == 1)), 1)
    distinct = np.where(np.diff(y_score_sorted))[0]
    threshold_indices = np.r_[distinct, y_true_sorted.size - 1]

    tps = np.cumsum(y_true_sorted == 1)[threshold_indices]
    fps = np.cumsum(y_true_sorted == 0)[threshold_indices]

    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / positives
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    thresholds = y_score_sorted[threshold_indices]
    return precision, recall, thresholds


def binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    precision, recall, _ = binary_precision_recall_curve(y_true, y_score)
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix_binary(y_true, y_pred)
    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    recall_pos = tp / max(tp + fn, 1)
    recall_neg = tn / max(tn + fp, 1)
    balanced_accuracy = 0.5 * (recall_pos + recall_neg)
    precision = tp / max(tp + fp, 1)
    f1 = 2.0 * precision * recall_pos / max(precision + recall_pos, EPS)

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "f1": float(f1),
        "roc_auc": binary_roc_auc(y_true, y_prob),
        "pr_auc": binary_pr_auc(y_true, y_prob),
    }


class DummyMeanRegressor:
    def __init__(self) -> None:
        self.mean_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None, record_every: int | None = None) -> "DummyMeanRegressor":
        del x_val, y_val, record_every
        del x
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], self.mean_, dtype=float)


class LinearRegressionClosedForm:
    def __init__(self) -> None:
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None, record_every: int | None = None) -> "LinearRegressionClosedForm":
        del x_val, y_val, record_every
        x_aug = np.c_[np.ones(x.shape[0]), x]
        theta = np.linalg.pinv(x_aug) @ y
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept_ + x @ self.coef_


class RidgeRegressionClosedForm:
    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None, record_every: int | None = None) -> "RidgeRegressionClosedForm":
        del x_val, y_val, record_every
        x_aug = np.c_[np.ones(x.shape[0]), x]
        reg = np.eye(x_aug.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        theta = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept_ + x @ self.coef_


class BayesianLinearRegression:
    def __init__(self, alpha: float, beta: float) -> None:
        self.alpha = alpha
        self.beta = beta
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None
        self.posterior_cov_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None, record_every: int | None = None) -> "BayesianLinearRegression":
        del x_val, y_val, record_every
        x_aug = np.c_[np.ones(x.shape[0]), x]
        prior_precision = np.eye(x_aug.shape[1]) * self.alpha
        prior_precision[0, 0] = 1e-8
        posterior_precision = prior_precision + self.beta * (x_aug.T @ x_aug)
        posterior_cov = np.linalg.inv(posterior_precision)
        posterior_mean = self.beta * posterior_cov @ x_aug.T @ y

        self.intercept_ = float(posterior_mean[0])
        self.coef_ = posterior_mean[1:]
        self.posterior_cov_ = posterior_cov
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept_ + x @ self.coef_

    def predict_std(self, x: np.ndarray) -> np.ndarray:
        x_aug = np.c_[np.ones(x.shape[0]), x]
        quad = np.sum((x_aug @ self.posterior_cov_) * x_aug, axis=1)
        variance = (1.0 / self.beta) + quad
        return np.sqrt(np.maximum(variance, EPS))


def _sample_multivariate_normal(
    mean: np.ndarray,
    covariance: np.ndarray,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    jitter = 1e-8
    eye = np.eye(covariance.shape[0])
    for _ in range(6):
        try:
            chol = np.linalg.cholesky(covariance + jitter * eye)
            noise = rng.normal(size=(n_samples, mean.shape[0]))
            return mean[None, :] + noise @ chol.T
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("Covariance is not numerically positive definite.")


class DummyMajorityClassifier:
    def __init__(self) -> None:
        self.majority_class_: int = 0
        self.prior_: float = 0.5

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None, record_every: int | None = None) -> "DummyMajorityClassifier":
        del x_val, y_val, record_every
        del x
        self.prior_ = float(np.mean(y))
        self.majority_class_ = int(self.prior_ >= 0.5)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], self.majority_class_, dtype=int)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs_pos = np.full(x.shape[0], self.prior_, dtype=float)
        probs_neg = 1.0 - probs_pos
        return np.c_[probs_neg, probs_pos]


class LogisticRegressionGD:
    def __init__(
        self,
        learning_rate: float,
        l2: float,
        class_weight: str | None,
        max_iter: int,
    ) -> None:
        self.learning_rate = learning_rate
        self.l2 = l2
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None
        self.history_: list[dict] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_every: int = 50,
    ) -> "LogisticRegressionGD":
        n_samples, n_features = x.shape
        weights = np.zeros(n_features, dtype=float)
        bias = np.array([0.0], dtype=float)
        sw = _binary_sample_weights(y, self.class_weight)
        self.history_ = []

        m_w = np.zeros_like(weights)
        v_w = np.zeros_like(weights)
        m_b = np.zeros_like(bias)
        v_b = np.zeros_like(bias)

        for step_idx in range(1, self.max_iter + 1):
            logits = x @ weights + bias[0]
            probs = sigmoid(logits)
            errors = (probs - y) * sw

            grad_w = (x.T @ errors) / n_samples + self.l2 * weights
            grad_b = np.array([np.mean(errors)], dtype=float)

            weights, m_w, v_w = _adam_step(
                weights, grad_w, m_w, v_w, step_idx, self.learning_rate
            )
            bias, m_b, v_b = _adam_step(
                bias, grad_b, m_b, v_b, step_idx, self.learning_rate
            )

            if step_idx % record_every == 0 or step_idx == 1 or step_idx == self.max_iter:
                train_prob = sigmoid(x @ weights + bias[0])
                train_loss = binary_cross_entropy_loss(y, train_prob)
                val_loss = None
                if x_val is not None and y_val is not None:
                    val_prob = sigmoid(x_val @ weights + bias[0])
                    val_loss = binary_cross_entropy_loss(y_val, val_prob)
                _append_history(self.history_, step_idx, train_loss, val_loss)

        self.intercept_ = float(bias[0])
        self.coef_ = weights
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs_pos = sigmoid(x @ self.coef_ + self.intercept_)
        probs_neg = 1.0 - probs_pos
        return np.c_[probs_neg, probs_pos]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


class GaussianNaiveBayesClassifier:
    def __init__(self, var_smoothing: float) -> None:
        self.var_smoothing = var_smoothing
        self.class_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None, record_every: int | None = None) -> "GaussianNaiveBayesClassifier":
        del x_val, y_val, record_every
        classes = np.array([0, 1], dtype=int)
        means = []
        variances = []
        priors = []

        global_var = np.var(x, axis=0) + EPS
        smoothing = self.var_smoothing * global_var

        for cls in classes:
            x_cls = x[y == cls]
            means.append(np.mean(x_cls, axis=0))
            variances.append(np.var(x_cls, axis=0) + smoothing)
            priors.append(x_cls.shape[0] / max(x.shape[0], 1))

        self.theta_ = np.vstack(means)
        self.var_ = np.vstack(variances)
        self.class_prior_ = np.array(priors, dtype=float)
        self.coef_ = (self.theta_[1] - self.theta_[0]) / np.sqrt(self.var_[1] + self.var_[0] + EPS)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        log_probs = []
        for idx in range(2):
            mean = self.theta_[idx]
            var = self.var_[idx]
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * var) + ((x - mean) ** 2) / var,
                axis=1,
            )
            log_probs.append(np.log(self.class_prior_[idx] + EPS) + log_likelihood)

        log_probs = np.column_stack(log_probs)
        probs = softmax(log_probs)
        return probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1).astype(int)


class MLPRegressorNumpy:
    def __init__(self, hidden_size: int, learning_rate: float, l2: float, max_iter: int, seed: int) -> None:
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.l2 = l2
        self.max_iter = max_iter
        self.seed = seed
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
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
    ) -> "MLPRegressorNumpy":
        n_samples, n_features = x.shape
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(n_features), size=(n_features, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=float)
        self.W2 = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_size), size=(self.hidden_size, 1))
        self.b2 = np.zeros(1, dtype=float)
        self.history_ = []

        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y))
        if self.y_std_ < EPS:
            self.y_std_ = 1.0
        y_std = ((y - self.y_mean_) / self.y_std_).reshape(-1, 1)

        m = {name: np.zeros_like(param) for name, param in self._params().items()}
        v = {name: np.zeros_like(param) for name, param in self._params().items()}

        for step_idx in range(1, self.max_iter + 1):
            z1 = x @ self.W1 + self.b1
            h = np.tanh(z1)
            y_pred = h @ self.W2 + self.b2
            residual = y_pred - y_std

            grad_W2 = (h.T @ residual) / n_samples + self.l2 * self.W2
            grad_b2 = np.mean(residual, axis=0)
            grad_h = residual @ self.W2.T
            grad_z1 = grad_h * (1.0 - h * h)
            grad_W1 = (x.T @ grad_z1) / n_samples + self.l2 * self.W1
            grad_b1 = np.mean(grad_z1, axis=0)

            grads = {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}
            self._update_params(grads, m, v, step_idx)

            if step_idx % record_every == 0 or step_idx == 1 or step_idx == self.max_iter:
                train_pred_std = (np.tanh(x @ self.W1 + self.b1) @ self.W2 + self.b2).ravel()
                train_loss = mean_squared_loss(y_std.ravel(), train_pred_std)
                val_loss = None
                if x_val is not None and y_val is not None:
                    y_val_std = (y_val - self.y_mean_) / self.y_std_
                    val_pred_std = (np.tanh(x_val @ self.W1 + self.b1) @ self.W2 + self.b2).ravel()
                    val_loss = mean_squared_loss(y_val_std, val_pred_std)
                _append_history(self.history_, step_idx, train_loss, val_loss)

        return self

    def _params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def _update_params(self, grads: dict[str, np.ndarray], m: dict[str, np.ndarray], v: dict[str, np.ndarray], step_idx: int) -> None:
        for name, grad in grads.items():
            param, m[name], v[name] = _adam_step(
                self._params()[name], grad, m[name], v[name], step_idx, self.learning_rate
            )
            setattr(self, name, param)

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.W1 + self.b1)
        y_pred = (h @ self.W2 + self.b2).ravel()
        return y_pred * self.y_std_ + self.y_mean_

    def hidden_features(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.W1 + self.b1)


class MLPClassifierNumpy:
    def __init__(
        self,
        hidden_size: int,
        learning_rate: float,
        l2: float,
        class_weight: str | None,
        max_iter: int,
        seed: int,
    ) -> None:
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.l2 = l2
        self.class_weight = class_weight
        self.max_iter = max_iter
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
    ) -> "MLPClassifierNumpy":
        n_samples, n_features = x.shape
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(n_features), size=(n_features, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=float)
        self.W2 = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_size), size=(self.hidden_size, 1))
        self.b2 = np.zeros(1, dtype=float)
        sw = _binary_sample_weights(y, self.class_weight).reshape(-1, 1)
        self.history_ = []

        m = {name: np.zeros_like(param) for name, param in self._params().items()}
        v = {name: np.zeros_like(param) for name, param in self._params().items()}
        y_col = y.reshape(-1, 1)

        for step_idx in range(1, self.max_iter + 1):
            z1 = x @ self.W1 + self.b1
            h = np.tanh(z1)
            logits = h @ self.W2 + self.b2
            probs = sigmoid(logits)
            error = (probs - y_col) * sw

            grad_W2 = (h.T @ error) / n_samples + self.l2 * self.W2
            grad_b2 = np.mean(error, axis=0)
            grad_h = error @ self.W2.T
            grad_z1 = grad_h * (1.0 - h * h)
            grad_W1 = (x.T @ grad_z1) / n_samples + self.l2 * self.W1
            grad_b1 = np.mean(grad_z1, axis=0)

            grads = {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}
            self._update_params(grads, m, v, step_idx)

            if step_idx % record_every == 0 or step_idx == 1 or step_idx == self.max_iter:
                train_prob = sigmoid((np.tanh(x @ self.W1 + self.b1) @ self.W2 + self.b2).ravel())
                train_loss = binary_cross_entropy_loss(y, train_prob)
                val_loss = None
                if x_val is not None and y_val is not None:
                    val_prob = sigmoid((np.tanh(x_val @ self.W1 + self.b1) @ self.W2 + self.b2).ravel())
                    val_loss = binary_cross_entropy_loss(y_val, val_prob)
                _append_history(self.history_, step_idx, train_loss, val_loss)

        return self

    def _params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def _update_params(self, grads: dict[str, np.ndarray], m: dict[str, np.ndarray], v: dict[str, np.ndarray], step_idx: int) -> None:
        for name, grad in grads.items():
            param, m[name], v[name] = _adam_step(
                self._params()[name], grad, m[name], v[name], step_idx, self.learning_rate
            )
            setattr(self, name, param)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.W1 + self.b1)
        probs_pos = sigmoid((h @ self.W2 + self.b2).ravel())
        probs_neg = 1.0 - probs_pos
        return np.c_[probs_neg, probs_pos]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)

    def hidden_features(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.W1 + self.b1)


class BayesianMLPRegressorLaplace:
    def __init__(
        self,
        hidden_size: int,
        learning_rate: float,
        feature_l2: float,
        posterior_alpha: float,
        posterior_beta: float,
        max_iter: int,
        seed: int,
    ) -> None:
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.feature_l2 = feature_l2
        self.posterior_alpha = posterior_alpha
        self.posterior_beta = posterior_beta
        self.max_iter = max_iter
        self.seed = seed
        self.backbone_: MLPRegressorNumpy | None = None
        self.output_posterior_: BayesianLinearRegression | None = None
        self.coef_ = None
        self.history_: list[dict] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_every: int = 50,
    ) -> "BayesianMLPRegressorLaplace":
        self.backbone_ = MLPRegressorNumpy(
            hidden_size=self.hidden_size,
            learning_rate=self.learning_rate,
            l2=self.feature_l2,
            max_iter=self.max_iter,
            seed=self.seed,
        ).fit(x, y, x_val=x_val, y_val=y_val, record_every=record_every)
        hidden = self.backbone_.hidden_features(x)
        y_std = (y - self.backbone_.y_mean_) / self.backbone_.y_std_
        self.output_posterior_ = BayesianLinearRegression(
            alpha=self.posterior_alpha,
            beta=self.posterior_beta,
        ).fit(hidden, y_std)
        self.history_ = list(self.backbone_.history_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        hidden = self.backbone_.hidden_features(x)
        pred_std = self.output_posterior_.predict(hidden)
        return pred_std * self.backbone_.y_std_ + self.backbone_.y_mean_

    def predict_std(self, x: np.ndarray) -> np.ndarray:
        hidden = self.backbone_.hidden_features(x)
        pred_std = self.output_posterior_.predict_std(hidden)
        return pred_std * self.backbone_.y_std_


class BayesianMLPClassifierLaplace:
    def __init__(
        self,
        hidden_size: int,
        learning_rate: float,
        feature_l2: float,
        posterior_alpha: float,
        class_weight: str | None,
        max_iter: int,
        mc_samples: int,
        seed: int,
    ) -> None:
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.feature_l2 = feature_l2
        self.posterior_alpha = posterior_alpha
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.mc_samples = mc_samples
        self.seed = seed
        self.backbone_: MLPClassifierNumpy | None = None
        self.map_mean_: np.ndarray | None = None
        self.posterior_cov_: np.ndarray | None = None
        self.coef_ = None
        self.history_: list[dict] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_every: int = 50,
    ) -> "BayesianMLPClassifierLaplace":
        self.backbone_ = MLPClassifierNumpy(
            hidden_size=self.hidden_size,
            learning_rate=self.learning_rate,
            l2=self.feature_l2,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            seed=self.seed,
        ).fit(x, y, x_val=x_val, y_val=y_val, record_every=record_every)

        hidden = self.backbone_.hidden_features(x)
        logistic_head = LogisticRegressionGD(
            learning_rate=0.05,
            l2=self.posterior_alpha,
            class_weight=self.class_weight,
            max_iter=3000,
        ).fit(hidden, y)

        phi = np.c_[np.ones(hidden.shape[0]), hidden]
        mean = np.r_[logistic_head.intercept_, logistic_head.coef_]
        probs = logistic_head.predict_proba(hidden)[:, 1]
        sample_weights = _binary_sample_weights(y, self.class_weight)
        r = probs * (1.0 - probs) * sample_weights
        precision = phi.T @ (phi * r[:, None])
        precision[1:, 1:] += self.posterior_alpha * np.eye(hidden.shape[1])
        precision += 1e-8 * np.eye(precision.shape[0])

        self.map_mean_ = mean
        self.posterior_cov_ = np.linalg.inv(precision)
        self.history_ = list(self.backbone_.history_)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        hidden = self.backbone_.hidden_features(x)
        phi = np.c_[np.ones(hidden.shape[0]), hidden]
        samples = _sample_multivariate_normal(
            self.map_mean_,
            self.posterior_cov_,
            n_samples=self.mc_samples,
            seed=self.seed + 17,
        )
        logits = phi @ samples.T
        probs_pos = np.mean(sigmoid(logits), axis=1)
        probs_neg = 1.0 - probs_pos
        return np.c_[probs_neg, probs_pos]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


class MixtureDensityNetworkRegressor:
    def __init__(
        self,
        hidden_size: int,
        n_components: int,
        learning_rate: float,
        l2: float,
        max_iter: int,
        seed: int,
    ) -> None:
        self.hidden_size = hidden_size
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.l2 = l2
        self.max_iter = max_iter
        self.seed = seed
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.W1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.W_pi: np.ndarray | None = None
        self.b_pi: np.ndarray | None = None
        self.W_mu: np.ndarray | None = None
        self.b_mu: np.ndarray | None = None
        self.W_sigma: np.ndarray | None = None
        self.b_sigma: np.ndarray | None = None
        self.history_: list[dict] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_every: int = 50,
    ) -> "MixtureDensityNetworkRegressor":
        n_samples, n_features = x.shape
        rng = np.random.default_rng(self.seed)

        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(n_features), size=(n_features, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=float)
        self.W_pi = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_size), size=(self.hidden_size, self.n_components))
        self.b_pi = np.zeros(self.n_components, dtype=float)
        self.W_mu = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_size), size=(self.hidden_size, self.n_components))
        self.b_mu = np.zeros(self.n_components, dtype=float)
        self.W_sigma = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_size), size=(self.hidden_size, self.n_components))
        self.b_sigma = np.zeros(self.n_components, dtype=float)

        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y))
        if self.y_std_ < EPS:
            self.y_std_ = 1.0
        y_std = ((y - self.y_mean_) / self.y_std_).reshape(-1, 1)
        self.history_ = []

        m = {name: np.zeros_like(param) for name, param in self._params().items()}
        v = {name: np.zeros_like(param) for name, param in self._params().items()}

        for step_idx in range(1, self.max_iter + 1):
            z1 = x @ self.W1 + self.b1
            h = np.tanh(z1)

            logits = h @ self.W_pi + self.b_pi
            pi = softmax(logits)
            mu = h @ self.W_mu + self.b_mu
            sigma_pre = h @ self.W_sigma + self.b_sigma
            sigma = softplus(sigma_pre) + 1e-3

            diff = y_std - mu
            log_comp = -0.5 * np.log(2.0 * np.pi) - np.log(sigma + EPS) - 0.5 * (diff / sigma) ** 2
            log_mix = np.log(pi + EPS) + log_comp
            log_prob = logsumexp(log_mix, axis=1)
            responsibilities = np.exp(log_mix - log_prob[:, None])

            d_logits = (pi - responsibilities) / n_samples
            d_mu = responsibilities * (mu - y_std) / (sigma * sigma) / n_samples
            d_sigma = responsibilities * (1.0 / (sigma + EPS) - (diff * diff) / (sigma**3 + EPS)) / n_samples
            d_sigma_pre = d_sigma * sigmoid(sigma_pre)

            grad_W_pi = h.T @ d_logits + self.l2 * self.W_pi
            grad_b_pi = np.sum(d_logits, axis=0)
            grad_W_mu = h.T @ d_mu + self.l2 * self.W_mu
            grad_b_mu = np.sum(d_mu, axis=0)
            grad_W_sigma = h.T @ d_sigma_pre + self.l2 * self.W_sigma
            grad_b_sigma = np.sum(d_sigma_pre, axis=0)

            grad_h = (
                d_logits @ self.W_pi.T
                + d_mu @ self.W_mu.T
                + d_sigma_pre @ self.W_sigma.T
            )
            grad_z1 = grad_h * (1.0 - h * h)
            grad_W1 = x.T @ grad_z1 + self.l2 * self.W1
            grad_b1 = np.sum(grad_z1, axis=0)

            grads = {
                "W1": grad_W1,
                "b1": grad_b1,
                "W_pi": grad_W_pi,
                "b_pi": grad_b_pi,
                "W_mu": grad_W_mu,
                "b_mu": grad_b_mu,
                "W_sigma": grad_W_sigma,
                "b_sigma": grad_b_sigma,
            }
            self._update_params(grads, m, v, step_idx)

            if step_idx % record_every == 0 or step_idx == 1 or step_idx == self.max_iter:
                train_loss = float(-np.mean(log_prob))
                val_loss = None
                if x_val is not None and y_val is not None:
                    y_val_std = ((y_val - self.y_mean_) / self.y_std_).reshape(-1, 1)
                    pi_val, mu_val, sigma_val = self._mixture_params(x_val)
                    diff_val = y_val_std - mu_val
                    log_comp_val = -0.5 * np.log(2.0 * np.pi) - np.log(sigma_val + EPS) - 0.5 * (diff_val / sigma_val) ** 2
                    log_mix_val = np.log(pi_val + EPS) + log_comp_val
                    log_prob_val = logsumexp(log_mix_val, axis=1)
                    val_loss = float(-np.mean(log_prob_val))
                _append_history(self.history_, step_idx, train_loss, val_loss)

        return self

    def _params(self) -> dict[str, np.ndarray]:
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W_pi": self.W_pi,
            "b_pi": self.b_pi,
            "W_mu": self.W_mu,
            "b_mu": self.b_mu,
            "W_sigma": self.W_sigma,
            "b_sigma": self.b_sigma,
        }

    def _update_params(self, grads: dict[str, np.ndarray], m: dict[str, np.ndarray], v: dict[str, np.ndarray], step_idx: int) -> None:
        for name, grad in grads.items():
            param, m[name], v[name] = _adam_step(
                self._params()[name], grad, m[name], v[name], step_idx, self.learning_rate
            )
            setattr(self, name, param)

    def _mixture_params(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.W1 + self.b1)
        pi = softmax(h @ self.W_pi + self.b_pi)
        mu = h @ self.W_mu + self.b_mu
        sigma = softplus(h @ self.W_sigma + self.b_sigma) + 1e-3
        return pi, mu, sigma

    def predict(self, x: np.ndarray) -> np.ndarray:
        pi, mu, _ = self._mixture_params(x)
        mean_std = np.sum(pi * mu, axis=1)
        return mean_std * self.y_std_ + self.y_mean_

    def predict_std(self, x: np.ndarray) -> np.ndarray:
        pi, mu, sigma = self._mixture_params(x)
        mean_std = np.sum(pi * mu, axis=1)
        second_moment = np.sum(pi * (sigma * sigma + mu * mu), axis=1)
        variance_std = np.maximum(second_moment - mean_std * mean_std, EPS)
        return np.sqrt(variance_std) * self.y_std_


def make_model(task_type: str, model_name: str, params: dict, seed: int):
    if task_type == "regression":
        if model_name == "dummy_mean":
            return DummyMeanRegressor()
        if model_name == "linear_regression":
            return LinearRegressionClosedForm()
        if model_name == "ridge":
            return RidgeRegressionClosedForm(alpha=params["alpha"])
        if model_name == "bayesian_mlp_regressor":
            return BayesianMLPRegressorLaplace(
                hidden_size=params["hidden_size"],
                learning_rate=params["learning_rate"],
                feature_l2=params["feature_l2"],
                posterior_alpha=params["posterior_alpha"],
                posterior_beta=params["posterior_beta"],
                max_iter=params["max_iter"],
                seed=seed,
            )
        if model_name == "mlp_regressor":
            return MLPRegressorNumpy(
                hidden_size=params["hidden_size"],
                learning_rate=params["learning_rate"],
                l2=params["l2"],
                max_iter=params["max_iter"],
                seed=seed,
            )
        if model_name == "mdn_regressor":
            return MixtureDensityNetworkRegressor(
                hidden_size=params["hidden_size"],
                n_components=params["n_components"],
                learning_rate=params["learning_rate"],
                l2=params["l2"],
                max_iter=params["max_iter"],
                seed=seed,
            )
        raise ValueError(f"Unsupported regression model: {model_name}")

    if model_name == "dummy_majority":
        return DummyMajorityClassifier()
    if model_name == "logistic_regression":
        return LogisticRegressionGD(
            learning_rate=params["learning_rate"],
            l2=params["l2"],
            class_weight=params["class_weight"],
            max_iter=params["max_iter"],
        )
    if model_name == "gaussian_naive_bayes":
        return GaussianNaiveBayesClassifier(var_smoothing=params["var_smoothing"])
    if model_name == "bayesian_mlp_classifier":
        return BayesianMLPClassifierLaplace(
            hidden_size=params["hidden_size"],
            learning_rate=params["learning_rate"],
            feature_l2=params["feature_l2"],
            posterior_alpha=params["posterior_alpha"],
            class_weight=params["class_weight"],
            max_iter=params["max_iter"],
            mc_samples=params["mc_samples"],
            seed=seed,
        )
    if model_name == "mlp_classifier":
        return MLPClassifierNumpy(
            hidden_size=params["hidden_size"],
            learning_rate=params["learning_rate"],
            l2=params["l2"],
            class_weight=params["class_weight"],
            max_iter=params["max_iter"],
            seed=seed,
        )
    raise ValueError(f"Unsupported classification model: {model_name}")


def model_grid(task_type: str) -> dict[str, list[dict]]:
    if task_type == "regression":
        return {
            "dummy_mean": [{}],
            "linear_regression": [{}],
            "ridge": [{"alpha": alpha} for alpha in [0.1, 1.0, 10.0, 100.0]],
            "bayesian_mlp_regressor": [
                {
                    "hidden_size": hidden_size,
                    "learning_rate": 0.01,
                    "feature_l2": 1e-4,
                    "posterior_alpha": posterior_alpha,
                    "posterior_beta": posterior_beta,
                    "max_iter": 1500,
                }
                for hidden_size in [16, 32]
                for posterior_alpha in [1.0, 10.0]
                for posterior_beta in [1.0, 5.0]
            ],
            "mlp_regressor": [
                {
                    "hidden_size": hidden_size,
                    "learning_rate": learning_rate,
                    "l2": 1e-4,
                    "max_iter": 1500,
                }
                for hidden_size in [16, 32]
                for learning_rate in [0.01, 0.03]
            ],
            "mdn_regressor": [
                {
                    "hidden_size": hidden_size,
                    "n_components": n_components,
                    "learning_rate": 0.005,
                    "l2": 1e-4,
                    "max_iter": 2000,
                }
                for hidden_size in [16]
                for n_components in [2, 3]
            ],
        }

    return {
        "dummy_majority": [{}],
        "logistic_regression": [
            {
                "learning_rate": 0.05,
                "l2": l2,
                "class_weight": class_weight,
                "max_iter": 3000,
            }
            for l2 in [0.0, 0.01, 0.1]
            for class_weight in [None, "balanced"]
        ],
        "gaussian_naive_bayes": [
            {"var_smoothing": var_smoothing}
            for var_smoothing in [1e-6, 1e-4, 1e-2]
        ],
        "bayesian_mlp_classifier": [
            {
                "hidden_size": hidden_size,
                "learning_rate": 0.01,
                "feature_l2": 1e-4,
                "posterior_alpha": posterior_alpha,
                "class_weight": class_weight,
                "max_iter": 2000,
                "mc_samples": 200,
            }
            for hidden_size in [16, 32]
            for posterior_alpha in [0.01, 0.1]
            for class_weight in [None, "balanced"]
        ],
        "mlp_classifier": [
            {
                "hidden_size": hidden_size,
                "learning_rate": learning_rate,
                "l2": 1e-4,
                "class_weight": class_weight,
                "max_iter": 2000,
            }
            for hidden_size in [16, 32]
            for learning_rate in [0.01, 0.03]
            for class_weight in [None, "balanced"]
        ],
    }


def extract_feature_coefficients(model, feature_names: list[str]) -> pd.DataFrame:
    coef = getattr(model, "coef_", None)
    if coef is None:
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])
    coef = np.ravel(np.asarray(coef, dtype=float))
    out = pd.DataFrame({"feature": feature_names, "coefficient": coef})
    out["abs_coefficient"] = np.abs(out["coefficient"])
    return out.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def select_score(task_type: str, metrics: dict[str, float]) -> tuple[float, float]:
    if task_type == "regression":
        return (-metrics["rmse"], -metrics["mae"])
    return (metrics["balanced_accuracy"], metrics["roc_auc"])
