# Changelog

This file tracks notable changes to Mylo, starting with the newest release.

## 0.2.0 - 2026-12-27

Mylo's second public release introduces classification algorithms,
feature standardization, classification metrics and educational
model inspection tools.

### Added

- Train `KNearestNeighbors` for binary and multiclass classification
  using Euclidean or Manhattan distance.
- Support uniform and inverse-distance voting.
- Inspect nearest neighbours and their distances using `kneighbors()`.
- Train `LogisticRegression` for binary classification using
  full-batch gradient descent.
- Configure the learning rate, number of epochs and decision threshold.
- Track binary cross-entropy loss after each training epoch using
  `loss_history_`.
- Estimate class probabilities using `predict_proba()` for both
  classification algorithms.
- Inspect trained classifiers using `summary()`, `show_shapes()`
  and `explain()`.
- Follow individual classification predictions through neighbour
  voting, feature contributions, sigmoid calculations and
  decision thresholds.
- Standardize features using `StandardScaler` and reverse
  transformations using `inverse_transform()`.
- Evaluate classification performance using `accuracy_score()`,
  `precision_score()`, `recall_score()`, `f1_score()` and
  `confusion_matrix()`.
- Provide mathematical explanations, executable examples and
  API documentation for the new functionality.

### Changed

- Simplified existing model implementations, input validation
  and evaluation metrics.
- Streamlined the automated test suite and development configuration.
- Updated model conventions and mathematical documentation.


## 0.1.0 — 2026-12-19

Mylo's first public release introduces linear regression, regression
metrics, dataset splitting and educational model inspection tools.

### Added

- Train `LinearRegression` with one or more features using ordinary
  least squares or gradient descent.
- Inspect the learned parameters and regression equation with `summary()`.
- Explore input dimensions and automatic reshaping with `show_shapes()`.
- Follow individual predictions step by step with `explain()`, including
  numerical substitution and each feature's contribution.
- Monitor gradient descent with `show_progress=True` and configurable
  progress intervals.
- Review the mean squared error after every training epoch using
  `loss_history_`.
- Split datasets with `train_test_split()`, including reproducible
  shuffling and stratified sampling.
- Evaluate predictions with `mean_absolute_error()`, `mean_squared_error()`,
  `root_mean_squared_error()` and `r2_score()`.
- Support Python lists, NumPy arrays and optional pandas inputs.
- Validate input shapes, numerical values, feature names and sample
  alignment.
- Provide Sphinx API documentation with mathematical expressions
  and executable Python examples.

### Requirements

- Python 3.11 or later
- NumPy 2.0 or later
- pandas 2.2.3 or later for optional pandas support

### Installation

Mylo is distributed on PyPI as `mylo-ml` and imported in Python as `mylo`.