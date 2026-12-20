# Changelog

This file tracks notable changes to Mylo, starting with the newest release.

## 0.1.0 — Unreleased

Mylo's first release focuses on linear regression. You can train a model,
inspect its equation and follow a prediction one calculation at a time.

### Added

- Train `LinearRegression` with one or more features using ordinary least
  squares or gradient descent.
- Inspect the fitted equation with `summary()`, see how inputs are reshaped
  with `show_shapes()` and trace each feature's contribution with `explain()`.
- Follow gradient descent with `show_progress=True` and review the mean
  squared error after every epoch in `loss_history_`.
- Split data with `train_test_split()`, including support for reproducible
  shuffling and stratified sampling.
- Evaluate predictions with `mean_absolute_error()`, `mean_squared_error()`,
  `root_mean_squared_error()` and `r2_score()`.
- Train and predict with Python lists, NumPy arrays and optional pandas
  inputs. Mylo checks input shapes, numerical values and feature alignment.
- Explore the mathematics behind linear regression through worked examples
  and an API reference in the Sphinx documentation.

### Requirements

- Python 3.11 or later
- NumPy 2.0 or later
- pandas 2.2.3 or later for optional pandas support