"""Pipeline construction and prediction for imbalanced classification.

Builds imblearn pipelines that combine preprocessing, SMOTE resampling,
and a classifier. Provides utilities to train and generate predictions
for downstream evaluation.
"""

import logging
from typing import Optional

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)

CLASSIFIERS = {
    "logistic_regression": lambda rs: LogisticRegression(
        max_iter=10_000, random_state=rs
    ),
    "linear_svc": lambda rs: LinearSVC(random_state=rs),
}


def build_pipeline(
    classifier: str = "logistic_regression",
    sampling_strategy: str = "auto",
    k_neighbors: int = 5,
    random_state: int = 42,
) -> object:
    """Build an imblearn pipeline with StandardScaler, SMOTE, and a classifier.

    The pipeline applies feature scaling, SMOTE oversampling during training,
    and a linear classifier.

    Args:
        classifier: Classifier name. One of 'logistic_regression' or 'linear_svc'.
        sampling_strategy: SMOTE resampling strategy. 'auto' equalizes all classes.
        k_neighbors: Number of nearest neighbors for SMOTE interpolation.
        random_state: Random seed for reproducibility.

    Returns:
        An imblearn Pipeline instance ready to be fitted.

    Raises:
        ValueError: If the classifier name is not recognized.

    Example:
        >>> pipeline = build_pipeline(classifier="logistic_regression")
        >>> pipeline.fit(X_train, y_train)
    """
    if classifier not in CLASSIFIERS:
        raise ValueError(
            f"Unknown classifier '{classifier}'. "
            f"Available: {list(CLASSIFIERS.keys())}"
        )

    logger.info(
        "Building pipeline: scaler -> SMOTE(k=%d, strategy=%s) -> %s",
        k_neighbors,
        sampling_strategy,
        classifier,
    )

    pipeline = make_pipeline(
        StandardScaler(),
        SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
        ),
        CLASSIFIERS[classifier](random_state),
    )

    return pipeline


def train_and_predict(
    pipeline: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    """Train a pipeline and generate predictions on the test set.

    Resampling (SMOTE) happens only during training. Predictions are made
    on the original (imbalanced) test data, mirroring real-world deployment.

    Args:
        pipeline: An imblearn Pipeline instance (from build_pipeline).
        X_train: Training feature matrix.
        y_train: Training target array.
        X_test: Test feature matrix.

    Returns:
        Predicted labels for the test set.

    Example:
        >>> y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        >>> print(f"Predictions shape: {y_pred.shape}")
    """
    logger.info("Training pipeline on %d samples...", len(X_train))
    pipeline.fit(X_train, y_train)
    logger.info("Training complete.")

    logger.info("Generating predictions on %d test samples...", len(X_test))
    y_pred = pipeline.predict(X_test)
    logger.info("Predictions generated.")

    return y_pred
