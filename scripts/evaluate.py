#!/usr/bin/env python3
"""
Run the full imbalanced model evaluation workflow.

Generates an imbalanced dataset, trains a pipeline with SMOTE resampling,
and evaluates the model using specialized imbalanced-learn metrics:
geometric mean score, index balanced accuracy, and the imbalanced
classification report.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --n-classes 2 --classifier linear_svc
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dataset
from src.metrics.evaluation import compute_all_metrics
from src.models.pipeline import build_pipeline, train_and_predict
from src.utils.helpers import format_results, setup_logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of samples to generate (default: 5000)",
    )
    parser.add_argument(
        "--n-classes",
        type=int,
        default=None,
        help="Number of target classes (default: 3)",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        choices=["logistic_regression", "linear_svc"],
        default=None,
        help="Classifier to use in the pipeline (default: logistic_regression)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        nargs="+",
        default=None,
        help="IBA alpha values (default: 0.1 0.5)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    """Run the imbalanced model evaluation workflow."""
    args = parse_args()
    setup_logging(args.log_level)

    # Load config from file or defaults
    config_path = args.config or str(
        Path(__file__).resolve().parent.parent / "config" / "default.yaml"
    )
    config = load_config(config_path)

    # Override config with CLI arguments
    ds = config["dataset"]
    pl = config["pipeline"]
    ev = config["evaluation"]

    if args.n_samples is not None:
        ds["n_samples"] = args.n_samples
    if args.n_classes is not None:
        ds["n_classes"] = args.n_classes
    if args.random_state is not None:
        ds["random_state"] = args.random_state
    if args.classifier is not None:
        pl["classifier"] = args.classifier
    if args.alpha is not None:
        ev["alpha_values"] = args.alpha

    random_state = ds["random_state"]

    # Step 1: Dataset and Model Setup
    logger.info("Step 1: Generating imbalanced dataset and building pipeline...")
    X_train, X_test, y_train, y_test = load_dataset(
        n_samples=ds["n_samples"],
        n_classes=ds["n_classes"],
        n_features=ds["n_features"],
        n_informative=ds["n_informative"],
        n_redundant=ds["n_redundant"],
        weights=ds["weights"],
        class_sep=ds["class_sep"],
        flip_y=ds["flip_y"],
        n_clusters_per_class=ds["n_clusters_per_class"],
        test_size=ds["test_size"],
        random_state=random_state,
    )

    pipeline = build_pipeline(
        classifier=pl["classifier"],
        sampling_strategy=pl["smote"]["sampling_strategy"],
        k_neighbors=pl["smote"]["k_neighbors"],
        random_state=random_state,
    )

    # Step 2: Generate Predictions
    logger.info("Step 2: Training pipeline and generating predictions...")
    y_pred = train_and_predict(pipeline, X_train, y_train, X_test)

    # Steps 3-5: Compute all evaluation metrics
    logger.info("Steps 3-5: Computing evaluation metrics...")
    results = compute_all_metrics(
        y_test,
        y_pred,
        alpha_values=ev["alpha_values"],
        target_names=ev.get("target_names"),
    )

    # Display results
    print("\n" + format_results(results))
    logger.info("Evaluation workflow completed successfully.")


if __name__ == "__main__":
    main()
