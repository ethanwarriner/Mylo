"""Check the maths and input rules for Mylo's regression metrics."""

import numpy as np
import pytest

from mylo.exceptions import InvalidShapeError
from mylo.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

ERROR_METRICS = (mean_absolute_error, mean_squared_error, root_mean_squared_error)
ALL_METRICS = (*ERROR_METRICS, r2_score)


# Prediction errors


@pytest.mark.parametrize(
    "actual, predicted, mae, mse, rmse",
    [
        ([1, 2, 3], [1, 2, 3], 0.0, 0.0, 0.0),
        ([1, 2, 3, 4], [2, 2, 5, 1], 1.5, 3.5, np.sqrt(3.5)),
        ([3, 5], [4, 4], 1.0, 1.0, 1.0),
        ([-5], [-2], 3.0, 9.0, 3.0),
        ([[1], [3]], [2, 5], 1.5, 2.5, np.sqrt(2.5)),
        (np.array([0.1]), np.array([0.4]), 0.3, 0.09, 0.3),
    ],
    ids=["perfect", "uneven", "opposite", "single", "column", "decimal"],
)
def test_error_metrics_known_results(actual, predicted, mae, mse, rmse):
    """Compare the three ways of measuring the same prediction errors."""
    assert mean_absolute_error(actual, predicted) == pytest.approx(mae)
    assert mean_squared_error(actual, predicted) == pytest.approx(mse)
    assert root_mean_squared_error(actual, predicted) == pytest.approx(rmse)


@pytest.mark.parametrize("metric", ERROR_METRICS)
def test_error_metrics_are_symmetric(metric):
    """Reversing the sign of every error leaves its magnitude unchanged."""
    actual = [1, 4, 8]
    predicted = [2, 2, 5]

    assert metric(actual, predicted) == metric(predicted, actual)


def test_rmse_weights_large_errors_more_heavily():
    """One miss of six has the same MAE as three misses of two, but a higher RMSE."""
    actual = [180, 200, 220]
    steady = [182, 202, 222]
    uneven = [180, 200, 226]

    assert mean_absolute_error(actual, steady) == mean_absolute_error(actual, uneven)
    assert root_mean_squared_error(actual, steady) < root_mean_squared_error(
        actual, uneven
    )


# Coefficient of determination


@pytest.mark.parametrize(
    "actual, predicted, expected",
    [
        ([1, 2, 3], [1, 2, 3], 1.0),
        ([1, 2, 3], [2, 2, 2], 0.0),
        ([[1], [2], [3]], [1, 2, 2], 0.5),
        ([1, 2, 3], [2, 3, 4], -0.5),
        ([1, 2, 3], [3, 2, 1], -3.0),
        ([0, 1e-9], [0, 1e-9], 1.0),
    ],
    ids=["perfect", "mean", "partial", "shifted", "reversed", "small-range"],
)
def test_r2_known_results(actual, predicted, expected):
    """Compare prediction errors with the errors from predicting the mean."""
    assert r2_score(actual, predicted) == pytest.approx(expected)


def test_r2_requires_two_samples():
    """One observation gives no variation to explain."""
    with pytest.raises(ValueError, match="at least two"):
        r2_score([5], [5])


@pytest.mark.parametrize("value", [5, 0.1])
def test_r2_rejects_constant_targets(value):
    """Constant targets give a zero denominator in the R² formula."""
    with pytest.raises(ValueError, match="all actual targets are equal"):
        r2_score([value, value, value], [1, 2, 3])


# Rules shared by all four metrics


@pytest.mark.parametrize("metric", ALL_METRICS)
def test_metrics_return_python_floats(metric):
    """Return one ordinary Python float for the entire set of predictions."""
    assert type(metric([1, 2, 3], [1, 2, 2])) is float


@pytest.mark.parametrize("metric", ALL_METRICS)
@pytest.mark.parametrize(
    "actual, predicted",
    [([], []), ([1, 2], [1]), ([1, 2], [[1, 2]])],
    ids=["empty", "different-lengths", "row-vector"],
)
def test_metrics_reject_invalid_shapes(metric, actual, predicted):
    """Every sample needs one actual value and one prediction."""
    with pytest.raises(InvalidShapeError):
        metric(actual, predicted)


@pytest.mark.parametrize("metric", ALL_METRICS)
@pytest.mark.parametrize(
    "actual, predicted",
    [([1, np.nan], [1, 2]), ([1, 2], [1, np.inf]), ([1, 2], [1, "cat"])],
    ids=["missing-target", "infinite-prediction", "text"],
)
def test_metrics_reject_invalid_values(metric, actual, predicted):
    """Only finite numbers can contribute to a regression score."""
    with pytest.raises(ValueError):
        metric(actual, predicted)
