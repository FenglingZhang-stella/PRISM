"""NumPy/SciPy evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr


def nonnegative_expression(raw: np.ndarray) -> np.ndarray:
    """Keep the signed regression output intact for training and archiving."""
    if not np.isfinite(raw).all():
        raise ValueError("Predictions must be finite")
    return np.maximum(raw, 0)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    correlation, p_value = pearsonr(x, y)
    correlation = float(correlation) if np.isfinite(correlation) else float("nan")
    p_value = float(p_value) if np.isfinite(p_value) else float("nan")
    return correlation, p_value


def finite_mean(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if valid.size else float("nan")


def gene_wise_pcc(
    true: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    correlations = np.empty(true.shape[1], dtype=np.float32)
    p_values = np.empty(true.shape[1], dtype=np.float32)
    for index in range(true.shape[1]):
        correlations[index], p_values[index] = safe_pearson(
            true[:, index], prediction[:, index]
        )
    return correlations, p_values


def spot_wise_pcc(
    true: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    correlations = np.empty(true.shape[0], dtype=np.float32)
    p_values = np.empty(true.shape[0], dtype=np.float32)
    for index in range(true.shape[0]):
        correlations[index], p_values[index] = safe_pearson(
            true[index], prediction[index]
        )
    return correlations, p_values


def mean_gene_pcc(true: np.ndarray, prediction: np.ndarray) -> float:
    correlations, _ = gene_wise_pcc(true, prediction)
    return finite_mean(correlations)


def mean_spot_pcc(true: np.ndarray, prediction: np.ndarray) -> float:
    correlations, _ = spot_wise_pcc(true, prediction)
    return finite_mean(correlations)
