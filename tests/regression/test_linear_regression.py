import numpy as np
import pytest

from mylo.exceptions import (
    FeatureMismatchError,
    InvalidParameterError,
    InvalidShapeError,
    NotTrainedError,
)
from mylo.regression import LinearRegression


def test_predict_before_training():
    with pytest.raises(NotTrainedError):
        LinearRegression().predict([[5]])


@pytest.mark.parametrize(
    "X, y, X_test",
    [
        ([1, 2, 3], [3, 5, 7], [4, 5]),
        ([[1], [2], [3]], [[3], [5], [7]], [[4], [5]]),
    ],
    ids=["flat", "column"],
)
def test_single_feature(X, y, X_test):
    """Fit y = 2x + 1 and return one prediction per sample for either input shape."""
    model = LinearRegression()
    result = model.train(X, y)

    assert result is None
    assert model.n_features_ == 1
    assert model.feature_names_ is None
    assert model.loss_history_ == []
    np.testing.assert_allclose(model.coefficients_, [2])
    assert model.intercept_ == pytest.approx(1)

    predictions = model.predict(X_test)
    assert predictions.shape == (2,)
    np.testing.assert_allclose(predictions, [9, 11])


def test_multiple_features():
    X = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 1]])
    y = np.array([5, 7, 2, 4, 6])
    original_X, original_y = X.copy(), y.copy()

    model = LinearRegression()
    model.train(X, y, solver="least_squares")

    assert model.n_features_ == 2
    np.testing.assert_allclose(model.coefficients_, [2, -3])
    assert model.intercept_ == pytest.approx(5)

    np.testing.assert_allclose(model.predict([1, 3]), [-2])

    predictions = model.predict([[1, 3], [4, 0], [2, 2]])

    np.testing.assert_allclose(predictions, [-2, 13, 3])
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(y, original_y)


def test_noisy_data():
    model = LinearRegression()
    model.train([0, 1, 2], [1, 2, 6])

    assert model.intercept_ == pytest.approx(0.5)
    np.testing.assert_allclose(model.coefficients_, [2.5])
    np.testing.assert_allclose(model.predict([3]), [8])


def test_duplicate_columns():
    model = LinearRegression()
    model.train([[1, 1], [2, 2], [3, 3]], [3, 5, 7])

    assert model.coefficients_.sum() == pytest.approx(2)

    np.testing.assert_allclose(model.predict([[4, 4], [5, 5]]), [9, 11])


@pytest.mark.parametrize("solver", ["unknown", None, 42])
def test_invalid_solver(solver):
    with pytest.raises(InvalidParameterError):
        LinearRegression().train([1, 2], [3, 5], solver=solver)


@pytest.mark.parametrize(
    ("X", "y", "error"),
    [
        ([], [], InvalidShapeError),
        ([1, 2, 3], [3, 5], InvalidShapeError),
        ([1, np.nan], [3, 5], ValueError),
        ([1, 2], [3, np.inf], ValueError),
    ],
)
def test_invalid_training_data(X, y, error):
    with pytest.raises(error):
        LinearRegression().train(X, y)


def test_invalid_prediction_data():
    model = LinearRegression()
    model.train([1, 2, 3], [3, 5, 7])

    with pytest.raises(FeatureMismatchError):
        model.predict([[4, 5]])

    with pytest.raises(ValueError):
        model.predict([np.nan])


def test_retraining():
    model = LinearRegression()
    model.train([1, 2, 3], [3, 5, 7])

    with pytest.raises(InvalidShapeError):
        model.train([1, 2, 3], [3, 5])

    np.testing.assert_allclose(model.predict([4]), [9])

    model.train([[0, 0], [1, 0], [0, 1]], [5, 7, 2])

    assert model.n_features_ == 2
    np.testing.assert_allclose(model.predict([[4, 0]]), [13])


def test_pandas_alignment():
    pd = pytest.importorskip("pandas")

    X = pd.DataFrame({"a": [0, 1, 0], "b": [0, 0, 1]})
    y = pd.Series([5, 7, 2])

    model = LinearRegression()
    model.train(X, y)

    assert model.feature_names_ == ("a", "b")
    np.testing.assert_allclose(model.predict(X), y)

    with pytest.raises(FeatureMismatchError):
        model.predict(X[["b", "a"]])

    with pytest.raises(InvalidShapeError):
        model.train(X, y.iloc[::-1])

    model.train([1, 2], [3, 5])

    assert model.feature_names_ is None
