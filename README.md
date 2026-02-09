# Imbalanced Model Evaluation

> Evaluate classifiers on imbalanced datasets using specialized metrics that account for class distribution skew.

## Overview

### What is this?

A workflow for evaluating machine learning models trained on imbalanced datasets -- where one class significantly outnumbers the others. Instead of relying on standard accuracy (which can be misleading when classes are skewed), this workflow uses metrics from [imbalanced-learn](https://imbalanced-learn.org/) that give equal weight to per-class performance.

### Why use this?

Standard accuracy is deceptive on imbalanced data. A model that always predicts the majority class can score 90%+ accuracy on a 9:1 class split while being completely useless for the minority class. This workflow computes metrics that penalize such behavior:

- **Geometric Mean Score** -- geometric mean of per-class recalls; drops to 0 if any class is completely missed
- **Index Balanced Accuracy (IBA)** -- adjusts any metric with a dominance penalty based on sensitivity-specificity gap
- **Imbalanced Classification Report** -- full per-class breakdown with precision, recall, specificity, f1, geometric mean, and IBA

### When to use this?

Use this workflow when:
- Your dataset has significant class imbalance (e.g., fraud detection, medical diagnosis, anomaly detection)
- Standard accuracy or F1-score fails to capture minority-class performance
- You need to compare resampling strategies or classifier configurations on imbalanced data
- You want a single report summarizing all relevant imbalanced evaluation metrics

**Example use cases:**
- Evaluating a fraud detection model where fraudulent transactions are <1% of total
- Comparing SMOTE variants on a medical diagnosis task with rare diseases
- Assessing an anomaly detection system where anomalies represent a small fraction of events

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-contrib-imbalanced-learn-imbalanced-model-evaluation.git
cd workflow-scikit-learn-contrib-imbalanced-learn-imbalanced-model-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full evaluation workflow with default settings
python scripts/evaluate.py

# Use a specific config file
python scripts/evaluate.py --config config/default.yaml

# Customize via CLI flags
python scripts/evaluate.py --n-classes 2 --classifier linear_svc --alpha 0.1 0.5

# Compare multiple classifiers side by side
python scripts/compare_classifiers.py
```

---

## Project Structure

```
workflow-scikit-learn-contrib-imbalanced-learn-imbalanced-model-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml               # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py             # Dataset generation and train/test splitting
│   ├── models/
│   │   ├── __init__.py
│   │   └── pipeline.py            # imblearn pipeline construction and prediction
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── evaluation.py          # Geometric mean, IBA, classification report
│   └── utils/
│       ├── __init__.py
│       └── helpers.py             # Logging setup and result formatting
├── scripts/
│   ├── evaluate.py                # Main evaluation entry point
│   └── compare_classifiers.py     # Side-by-side classifier comparison
└── tests/
    ├── __init__.py
    └── test_evaluation.py         # Unit tests for all components
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized by responsibility: data generation (`src/data/`), model pipeline construction (`src/models/`), and evaluation metrics (`src/metrics/`). Entry point scripts live in `scripts/` to keep the source modules importable and testable independently.

---

## Configuration

All parameters can be set via the YAML config file or overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset.n_samples` | Total number of generated samples | `5000` |
| `dataset.n_classes` | Number of target classes | `3` |
| `dataset.weights` | Class weight distribution | `[0.1, 0.9]` |
| `dataset.test_size` | Fraction of data reserved for testing | `0.25` |
| `pipeline.classifier` | Classifier type (`logistic_regression` or `linear_svc`) | `logistic_regression` |
| `pipeline.smote.sampling_strategy` | SMOTE resampling strategy | `auto` |
| `pipeline.smote.k_neighbors` | SMOTE nearest neighbors count | `5` |
| `evaluation.alpha_values` | IBA alpha parameters | `[0.1, 0.5]` |
| `evaluation.digits` | Decimal places in the report | `2` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 5 steps:

1. **Dataset and Model Setup** -- Generate a synthetic imbalanced dataset using `sklearn.datasets.make_classification` with configurable class weights. Split into train/test with stratified sampling. Build an imblearn pipeline: `StandardScaler -> SMOTE -> Classifier`.

2. **Generate Predictions** -- Fit the pipeline on training data (SMOTE resampling happens here) and predict on the held-out test set. Predictions reflect real-world behavior on naturally distributed data.

3. **Compute Geometric Mean Score** -- Calculate the geometric mean of per-class recall values. A score of 1.0 means perfect classification across all classes. The score drops to 0 if any class has zero recall.

4. **Compute Index Balanced Accuracy** -- Apply `make_index_balanced_accuracy` to create a dominance-penalized version of the geometric mean. The `alpha` parameter (0 to 1) controls penalty strength.

5. **Generate Imbalanced Classification Report** -- Produce a per-class report with precision, recall, specificity, f1, geometric mean, and IBA. Includes macro and weighted averages.

### Advanced Options

```bash
# Binary classification with LinearSVC
python scripts/evaluate.py --n-classes 2 --classifier linear_svc

# Larger dataset with debug logging
python scripts/evaluate.py --n-samples 20000 --log-level DEBUG

# Custom IBA alpha values
python scripts/evaluate.py --alpha 0.05 0.1 0.25 0.5

# Compare classifiers on a binary problem
python scripts/compare_classifiers.py --n-classes 2 --n-samples 10000
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows PEP 8 conventions.

---

## References

- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- [imbalanced-learn metrics reference](https://imbalanced-learn.org/stable/references/metrics.html)
- [imbalanced-learn GitHub repository](https://github.com/scikit-learn-contrib/imbalanced-learn)
- [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

## License

MIT
