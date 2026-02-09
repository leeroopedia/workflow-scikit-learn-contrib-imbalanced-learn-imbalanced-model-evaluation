"""Evaluation metrics for imbalanced classification.

Provides functions to compute specialized metrics from imbalanced-learn:
- Geometric Mean Score: geometric mean of per-class recall values
- Index Balanced Accuracy (IBA): meta-metric penalizing imbalanced per-class performance
- Imbalanced Classification Report: comprehensive per-class report with
  precision, recall, specificity, f1, geometric mean, and IBA

These metrics are more informative than standard accuracy for imbalanced problems,
as they account for class distribution skew.
"""

import logging
from typing import Optional, Union

import numpy as np
from imblearn.metrics import (
    classification_report_imbalanced,
    geometric_mean_score,
    make_index_balanced_accuracy,
    sensitivity_score,
    specificity_score,
)

logger = logging.getLogger(__name__)


def compute_geometric_mean(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "multiclass",
    correction: float = 0.0,
) -> float:
    """Compute the geometric mean of per-class recall values.

    The geometric mean score ranges from 0 to 1, where 1 indicates perfect
    classification across all classes. It penalizes models that perform well
    on some classes but poorly on others.

    Args:
        y_true: Ground truth target labels.
        y_pred: Predicted labels from the classifier.
        average: Averaging method. Options: 'multiclass', 'binary',
            'macro', 'weighted', 'micro', or None for per-class scores.
        correction: Value to substitute for zero recall in any class.
            Default 0.0 means geometric mean is 0 if any class has zero recall.

    Returns:
        Geometric mean score as a float between 0.0 and 1.0.

    Example:
        >>> score = compute_geometric_mean(y_true, y_pred)
        >>> print(f"Geometric Mean: {score:.4f}")
    """
    score = geometric_mean_score(
        y_true, y_pred, average=average, correction=correction
    )
    logger.info("Geometric mean score (average=%s): %.4f", average, score)
    return score


def compute_index_balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.1,
    squared: bool = True,
    base_metric: str = "geometric_mean",
) -> float:
    """Compute the Index Balanced Accuracy (IBA) for a given base metric.

    IBA adjusts a scoring function to penalize imbalanced per-class performance.
    It wraps a base metric with a dominance factor:
        IBA = (1 + alpha * dominance) * metric_score

    where dominance = sensitivity - specificity.

    Args:
        y_true: Ground truth target labels.
        y_pred: Predicted labels from the classifier.
        alpha: Weighting factor for the dominance penalty (0 to 1).
            Higher values apply stronger penalty for imbalanced per-class results.
        squared: Whether to square the base metric before weighting.
        base_metric: The base scoring function to wrap. Currently supports
            'geometric_mean' (default).

    Returns:
        IBA-adjusted score as a float.

    Example:
        >>> iba = compute_index_balanced_accuracy(y_true, y_pred, alpha=0.1)
        >>> print(f"IBA (alpha=0.1): {iba:.4f}")
    """
    iba_scorer = make_index_balanced_accuracy(alpha=alpha, squared=squared)
    wrapped_metric = iba_scorer(geometric_mean_score)

    score = wrapped_metric(y_true, y_pred)
    logger.info("IBA (alpha=%.2f, squared=%s): %.4f", alpha, squared, score)
    return score


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[list[str]] = None,
    digits: int = 2,
    alpha: float = 0.1,
    output_dict: bool = False,
) -> Union[str, dict]:
    """Generate a comprehensive imbalanced classification report.

    Extends sklearn's classification_report with additional columns:
    - Specificity (true negative rate)
    - Geometric mean per class
    - Index Balanced Accuracy (IBA) per class

    Args:
        y_true: Ground truth target labels.
        y_pred: Predicted labels from the classifier.
        target_names: Display names for each class. If None, class labels are used.
        digits: Number of decimal places for formatting.
        alpha: IBA alpha parameter controlling imbalance penalty.
        output_dict: If True, return a dict instead of a formatted string.

    Returns:
        Formatted report string or dict with per-class and averaged metrics.

    Example:
        >>> report = generate_classification_report(y_true, y_pred)
        >>> print(report)
    """
    logger.info("Generating imbalanced classification report (digits=%d, alpha=%.2f)", digits, alpha)

    report = classification_report_imbalanced(
        y_true,
        y_pred,
        target_names=target_names,
        digits=digits,
        alpha=alpha,
        output_dict=output_dict,
    )

    return report


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha_values: Optional[list[float]] = None,
    target_names: Optional[list[str]] = None,
) -> dict:
    """Compute all imbalanced evaluation metrics in a single call.

    Runs the full evaluation pipeline: geometric mean, sensitivity, specificity,
    IBA at multiple alpha values, and the full classification report.

    Args:
        y_true: Ground truth target labels.
        y_pred: Predicted labels from the classifier.
        alpha_values: List of alpha values for IBA computation.
            Defaults to [0.1, 0.5].
        target_names: Display names for each class in the report.

    Returns:
        Dictionary containing all computed metrics:
        - 'geometric_mean': float
        - 'sensitivity': float (macro average)
        - 'specificity': float (macro average)
        - 'iba': dict mapping alpha values to IBA scores
        - 'classification_report': formatted string
        - 'classification_report_dict': dict with per-class metrics

    Example:
        >>> results = compute_all_metrics(y_true, y_pred)
        >>> print(f"Geometric Mean: {results['geometric_mean']:.4f}")
    """
    if alpha_values is None:
        alpha_values = [0.1, 0.5]

    logger.info("Computing all imbalanced evaluation metrics...")

    results = {
        "geometric_mean": compute_geometric_mean(y_true, y_pred),
        "sensitivity": float(sensitivity_score(y_true, y_pred, average="macro")),
        "specificity": float(specificity_score(y_true, y_pred, average="macro")),
        "iba": {},
        "classification_report": generate_classification_report(
            y_true, y_pred, target_names=target_names
        ),
        "classification_report_dict": generate_classification_report(
            y_true, y_pred, target_names=target_names, output_dict=True
        ),
    }

    for alpha in alpha_values:
        results["iba"][alpha] = compute_index_balanced_accuracy(
            y_true, y_pred, alpha=alpha
        )

    logger.info("All metrics computed successfully.")
    return results
