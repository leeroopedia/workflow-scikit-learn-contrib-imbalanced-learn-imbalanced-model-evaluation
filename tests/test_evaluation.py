"""Tests for the imbalanced model evaluation workflow."""

import numpy as np
import pytest

from src.data.dataset import generate_imbalanced_dataset, load_dataset
from src.metrics.evaluation import (
    compute_all_metrics,
    compute_geometric_mean,
    compute_index_balanced_accuracy,
    generate_classification_report,
)
from src.models.pipeline import build_pipeline, train_and_predict


@pytest.fixture
def binary_dataset():
    """Generate a small binary imbalanced dataset."""
    return load_dataset(n_samples=500, n_classes=2, random_state=42)


@pytest.fixture
def multiclass_dataset():
    """Generate a small multiclass imbalanced dataset."""
    return load_dataset(n_samples=500, n_classes=3, random_state=42)


class TestDataset:
    """Tests for dataset generation."""

    def test_generate_imbalanced_dataset_shape(self):
        X, y = generate_imbalanced_dataset(n_samples=100, n_features=10)
        assert X.shape == (100, 10)
        assert y.shape == (100,)

    def test_generate_imbalanced_dataset_classes(self):
        X, y = generate_imbalanced_dataset(n_classes=3)
        assert len(np.unique(y)) == 3

    def test_load_dataset_split(self):
        X_train, X_test, y_train, y_test = load_dataset(
            n_samples=100, test_size=0.25
        )
        assert len(X_train) == 75
        assert len(X_test) == 25


class TestPipeline:
    """Tests for pipeline construction and prediction."""

    def test_build_pipeline_logistic(self):
        pipeline = build_pipeline(classifier="logistic_regression")
        assert pipeline is not None
        assert len(pipeline.steps) == 3

    def test_build_pipeline_svc(self):
        pipeline = build_pipeline(classifier="linear_svc")
        assert pipeline is not None

    def test_build_pipeline_invalid_classifier(self):
        with pytest.raises(ValueError, match="Unknown classifier"):
            build_pipeline(classifier="nonexistent")

    def test_train_and_predict(self, binary_dataset):
        X_train, X_test, y_train, y_test = binary_dataset
        pipeline = build_pipeline(classifier="logistic_regression")
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        assert y_pred.shape == y_test.shape
        assert set(np.unique(y_pred)).issubset(set(np.unique(y_train)))


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_geometric_mean_perfect(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        score = compute_geometric_mean(y_true, y_pred)
        assert score == pytest.approx(1.0)

    def test_geometric_mean_range(self, binary_dataset):
        X_train, X_test, y_train, y_test = binary_dataset
        pipeline = build_pipeline()
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        score = compute_geometric_mean(y_test, y_pred)
        assert 0.0 <= score <= 1.0

    def test_iba_range(self, binary_dataset):
        X_train, X_test, y_train, y_test = binary_dataset
        pipeline = build_pipeline()
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        iba = compute_index_balanced_accuracy(y_test, y_pred, alpha=0.1)
        assert iba >= 0.0

    def test_classification_report_string(self, binary_dataset):
        X_train, X_test, y_train, y_test = binary_dataset
        pipeline = build_pipeline()
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        report = generate_classification_report(y_test, y_pred)
        assert isinstance(report, str)
        assert "pre" in report  # Header column
        assert "geo" in report  # Geometric mean column

    def test_classification_report_dict(self, binary_dataset):
        X_train, X_test, y_train, y_test = binary_dataset
        pipeline = build_pipeline()
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        report = generate_classification_report(y_test, y_pred, output_dict=True)
        assert isinstance(report, dict)

    def test_compute_all_metrics(self, multiclass_dataset):
        X_train, X_test, y_train, y_test = multiclass_dataset
        pipeline = build_pipeline()
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        results = compute_all_metrics(y_test, y_pred, alpha_values=[0.1, 0.5])
        assert "geometric_mean" in results
        assert "sensitivity" in results
        assert "specificity" in results
        assert "iba" in results
        assert 0.1 in results["iba"]
        assert 0.5 in results["iba"]
        assert "classification_report" in results
        assert "classification_report_dict" in results
