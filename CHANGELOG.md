# Changelog

This file tracks notable changes to Mylo, starting with the newest release.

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