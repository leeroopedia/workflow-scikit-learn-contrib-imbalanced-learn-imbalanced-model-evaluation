"""Dataset generation and loading for imbalanced classification evaluation.

Provides functions to create synthetic imbalanced datasets suitable for
demonstrating and testing imbalanced-learn evaluation metrics.
"""

import logging
from typing import Optional

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def generate_imbalanced_dataset(
    n_samples: int = 5000,
    n_classes: int = 3,
    n_features: int = 20,
    n_informative: int = 10,
    n_redundant: int = 1,
    weights: Optional[list[float]] = None,
    class_sep: float = 2.0,
    flip_y: float = 0.0,
    n_clusters_per_class: int = 4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic imbalanced classification dataset.

    Uses sklearn's make_classification to create a dataset with specified
    class weight imbalance.

    Args:
        n_samples: Total number of samples to generate.
        n_classes: Number of target classes.
        n_features: Total number of features.
        n_informative: Number of informative features.
        n_redundant: Number of redundant features.
        weights: Class weight distribution. For n_classes=3,
            provide 2 weights (third is inferred). Defaults to [0.1, 0.9].
        class_sep: Factor multiplying the hypercube size for class separation.
        flip_y: Fraction of samples whose class is randomly flipped.
        n_clusters_per_class: Number of clusters per class.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X, y) where X is the feature matrix and y is the target array.

    Example:
        >>> X, y = generate_imbalanced_dataset(n_samples=1000, n_classes=2)
        >>> print(f"Shape: {X.shape}, Classes: {np.unique(y)}")
    """
    if weights is None:
        weights = [0.1, 0.9]

    logger.info(
        "Generating imbalanced dataset: %d samples, %d classes, weights=%s",
        n_samples,
        n_classes,
        weights,
    )

    X, y = make_classification(
        n_samples=n_samples,
        n_classes=n_classes,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        weights=weights,
        class_sep=class_sep,
        flip_y=flip_y,
        n_clusters_per_class=n_clusters_per_class,
        random_state=random_state,
    )

    unique, counts = np.unique(y, return_counts=True)
    for cls, count in zip(unique, counts):
        logger.info("  Class %d: %d samples (%.1f%%)", cls, count, 100 * count / len(y))

    return X, y


def load_dataset(
    n_samples: int = 5000,
    n_classes: int = 3,
    test_size: float = 0.25,
    random_state: int = 42,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate an imbalanced dataset and split into train/test sets.

    Convenience function that combines dataset generation with stratified
    train/test splitting.

    Args:
        n_samples: Total number of samples.
        n_classes: Number of target classes.
        test_size: Fraction of data reserved for testing.
        random_state: Random seed for reproducibility.
        **kwargs: Additional arguments passed to generate_imbalanced_dataset.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).

    Example:
        >>> X_train, X_test, y_train, y_test = load_dataset(n_samples=1000)
        >>> print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    """
    X, y = generate_imbalanced_dataset(
        n_samples=n_samples,
        n_classes=n_classes,
        random_state=random_state,
        **kwargs,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    logger.info(
        "Split dataset: train=%d samples, test=%d samples",
        len(X_train),
        len(X_test),
    )

    return X_train, X_test, y_train, y_test
