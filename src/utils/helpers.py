"""Utility helpers for logging setup and result formatting."""

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for the evaluation workflow.

    Args:
        level: Logging level string (e.g., 'INFO', 'DEBUG', 'WARNING').
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )


def format_results(results: dict) -> str:
    """Format evaluation results into a readable summary string.

    Args:
        results: Dictionary of metrics from compute_all_metrics.

    Returns:
        Formatted multi-line string summarizing all metrics.
    """
    lines = [
        "=" * 60,
        "  Imbalanced Model Evaluation Results",
        "=" * 60,
        "",
        f"  Geometric Mean Score:  {results['geometric_mean']:.4f}",
        f"  Sensitivity (macro):   {results['sensitivity']:.4f}",
        f"  Specificity (macro):   {results['specificity']:.4f}",
        "",
        "  Index Balanced Accuracy (IBA):",
    ]

    for alpha, score in sorted(results["iba"].items()):
        lines.append(f"    alpha={alpha:.2f}: {score:.4f}")

    lines.extend([
        "",
        "-" * 60,
        "  Imbalanced Classification Report",
        "-" * 60,
        "",
        results["classification_report"],
    ])

    return "\n".join(lines)
