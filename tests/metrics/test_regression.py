import numpy as np
import pytest

from mylo.exceptions import InvalidShapeError
from mylo.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


@pytest.mark.parametrize(
    "actual, predicted, expected",
    [
        ([1, 2, 3], [1, 2, 3], 0.0),
        ([1, 2, 3, 4], [1, 2, 4, 5], 0.5),
        ([1, 3], [2, 5], 2.5),
        ([3, 5], [4, 4], 1.0),
        ([[1], [3]], [2, 5], 2.5),
        (np.array([0.1]), np.array([0.4]), 0.09),
    ],
    ids=[
        "perfect",
        "example",
        "unequal-errors",
        "opposite-errors",
        "column",
        "decimal",
    ],
)
def test_mse_known_results(actual, predicted, expected):
    result = mean_squared_error(actual, predicted)

    assert type(result) is float
    assert result == pytest.approx(expected)


def test_mse_is_symmetric():
    actual = [1, 4, 8]
    predicted = [2, 2, 5]

    assert mean_squared_error(actual, predicted) == mean_squared_error(
        predicted, actual
    )


@pytest.mark.parametrize(
    "actual, predicted",
    [([], []), ([1, 2], [1]), ([1, 2], [[1, 2]])],
)
def test_mse_rejects_invalid_shapes(actual, predicted):
    with pytest.raises(InvalidShapeError):
        mean_squared_error(actual, predicted)


@pytest.mark.parametrize(
    "actual, predicted",
    [([np.nan], [1]), ([1], [np.inf]), ([1], ["cat"])],
)
def test_mse_rejects_invalid_values(actual, predicted):
    with pytest.raises(ValueError):
        mean_squared_error(actual, predicted)


# Coefficient of determination (R²)


@pytest.mark.parametrize(
    "actual, predicted, expected",
    [
        ([1, 2, 3], [1, 2, 3], 1.0),
        ([1, 2, 3], [2, 2, 2], 0.0),
        ([1, 2, 3], [1, 2, 2], 0.5),
        ([1, 2, 3], [3, 2, 1], -3.0),
        ([[1], [2], [3]], [1, 2, 2], 0.5),
        ([0, 1e-9], [0, 1e-9], 1.0),
        ([1, 2, 3], [2, 3, 4], -0.5),
    ],
    ids=[
        "perfect",
        "mean",
        "partial",
        "negative",
        "column",
        "small-range",
        "perfect-correlation-negative-r2",
    ],
)
def test_r2_known_results(actual, predicted, expected):
    result = r2_score(actual, predicted)

    assert type(result) is float
    assert result == pytest.approx(expected)


def test_r2_requires_two_samples():
    with pytest.raises(ValueError, match="at least two"):
        r2_score([5], [5])


@pytest.mark.parametrize("value", [5, 0.1])
def test_r2_rejects_constant_targets(value):
    with pytest.raises(ValueError, match="all actual targets are equal"):
        r2_score([value, value, value], [1, 2, 3])


def test_r2_rejects_mismatched_lengths():
    with pytest.raises(InvalidShapeError):
        r2_score([1, 2, 3], [1, 2])


@pytest.mark.parametrize(
    "actual, predicted",
    [([1, np.nan], [1, 2]), ([1, 2], [1, np.inf])],
)
def test_r2_rejects_non_finite_values(actual, predicted):
    with pytest.raises(ValueError):
        r2_score(actual, predicted)


# Mean Absolute Error (MAE)


@pytest.mark.parametrize(
    "actual, predicted, expected",
    [
        ([1, 2, 3], [1, 2, 3], 0.0),
        ([1, 2, 3, 4], [2, 2, 5, 1], 1.5),
        ([3, 5], [4, 4], 1.0),
        ([-5], [-2], 3.0),
        ([[1], [3]], [2, 5], 1.5),
        (np.array([0.1]), np.array([0.4]), 0.3),
    ],
    ids=["perfect", "example", "opposite-errors", "single", "column", "decimal"],
)
def test_mae_known_results(actual, predicted, expected):
    result = mean_absolute_error(actual, predicted)

    assert type(result) is float
    assert result == pytest.approx(expected)


def test_mae_is_symmetric():
    actual = [1, 4, 8]
    predicted = [2, 2, 5]

    assert mean_absolute_error(actual, predicted) == mean_absolute_error(
        predicted, actual
    )


@pytest.mark.parametrize("actual, predicted", [([], []), ([1, 2], [1])])
def test_mae_rejects_invalid_shapes(actual, predicted):
    with pytest.raises(InvalidShapeError):
        mean_absolute_error(actual, predicted)


@pytest.mark.parametrize(
    "actual, predicted",
    [([np.nan], [1]), ([1], [np.inf])],
)
def test_mae_rejects_non_finite_values(actual, predicted):
    with pytest.raises(ValueError):
        mean_absolute_error(actual, predicted)


# Root Mean Squared Error (RMSE)


@pytest.mark.parametrize(
    "actual, predicted, expected",
    [
        ([1, 2], [1, 2], 0.0),
        ([1, 2, 3, 4], [2, 2, 5, 1], np.sqrt(3.5)),
        ([-5], [-2], 3.0),
        ([[1], [3]], [2, 5], np.sqrt(2.5)),
        ([0, 0], [-2, 2], 2.0),
    ],
    ids=["perfect", "example", "single", "column", "opposite-errors"],
)
def test_rmse_known_results(actual, predicted, expected):
    result = root_mean_squared_error(actual, predicted)

    assert type(result) is float
    assert result == pytest.approx(expected)


def test_rmse_weights_large_errors_more_heavily():
    actual = [180, 200, 220]
    steady = [182, 202, 222]
    uneven = [180, 200, 226]

    assert mean_absolute_error(actual, steady) == mean_absolute_error(actual, uneven)
    assert root_mean_squared_error(actual, steady) < root_mean_squared_error(
        actual, uneven
    )


@pytest.mark.parametrize("actual, predicted", [([], []), ([1, 2], [1])])
def test_rmse_rejects_invalid_shapes(actual, predicted):
    with pytest.raises(InvalidShapeError):
        root_mean_squared_error(actual, predicted)


@pytest.mark.parametrize(
    "actual, predicted",
    [([np.nan], [1]), ([1], [np.inf])],
)
def test_rmse_rejects_non_finite_values(actual, predicted):
    with pytest.raises(ValueError):
        root_mean_squared_error(actual, predicted)
