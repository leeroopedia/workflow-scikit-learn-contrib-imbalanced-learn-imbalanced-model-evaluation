#!/usr/bin/env python3
"""
Compare multiple classifiers using imbalanced evaluation metrics.

Trains multiple pipeline configurations on the same imbalanced dataset
and produces a side-by-side comparison of evaluation metrics.

Usage:
    python scripts/compare_classifiers.py
    python scripts/compare_classifiers.py --n-samples 10000
    python scripts/compare_classifiers.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dataset
from src.metrics.evaluation import compute_all_metrics
from src.models.pipeline import build_pipeline, train_and_predict
from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-samples", type=int, default=5000, help="Number of samples (default: 5000)"
    )
    parser.add_argument(
        "--n-classes", type=int, default=3, help="Number of classes (default: 3)"
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    """Compare classifiers on an imbalanced dataset."""
    args = parse_args()
    setup_logging(args.log_level)

    # Generate dataset
    X_train, X_test, y_train, y_test = load_dataset(
        n_samples=args.n_samples,
        n_classes=args.n_classes,
        random_state=args.random_state,
    )

    classifiers = ["logistic_regression", "linear_svc"]
    all_results = {}

    for clf_name in classifiers:
        logger.info("Evaluating classifier: %s", clf_name)
        pipeline = build_pipeline(
            classifier=clf_name, random_state=args.random_state
        )
        y_pred = train_and_predict(pipeline, X_train, y_train, X_test)
        results = compute_all_metrics(y_test, y_pred)
        all_results[clf_name] = results

    # Print comparison table
    print("\n" + "=" * 70)
    print("  Classifier Comparison on Imbalanced Dataset")
    print("=" * 70)
    print(f"\n  Dataset: {args.n_samples} samples, {args.n_classes} classes")
    print(f"  Train: {len(y_train)} samples, Test: {len(y_test)} samples\n")

    header = f"  {'Metric':<30} " + " ".join(
        f"{name:>20}" for name in classifiers
    )
    print(header)
    print("  " + "-" * (30 + 21 * len(classifiers)))

    metrics = [
        ("Geometric Mean", "geometric_mean"),
        ("Sensitivity (macro)", "sensitivity"),
        ("Specificity (macro)", "specificity"),
    ]

    for display_name, key in metrics:
        values = " ".join(
            f"{all_results[name][key]:>20.4f}" for name in classifiers
        )
        print(f"  {display_name:<30} {values}")

    # IBA scores
    for alpha in [0.1, 0.5]:
        display_name = f"IBA (alpha={alpha})"
        values = " ".join(
            f"{all_results[name]['iba'].get(alpha, float('nan')):>20.4f}"
            for name in classifiers
        )
        print(f"  {display_name:<30} {values}")

    print()

    # Print individual reports
    for clf_name in classifiers:
        print(f"\n{'='*60}")
        print(f"  Classification Report: {clf_name}")
        print(f"{'='*60}\n")
        print(all_results[clf_name]["classification_report"])

    logger.info("Comparison completed.")


if __name__ == "__main__":
    main()
