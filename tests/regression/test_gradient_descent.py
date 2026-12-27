import numpy as np
import pytest

from mylo.exceptions import InvalidParameterError
from mylo.regression import LinearRegression


def test_first_update():
    model = LinearRegression()
    model.train([1, 2], [3, 5], solver="gradient_descent", learning_rate=0.1, epochs=1)

    np.testing.assert_allclose(model.coefficients_, [1.3])
    assert model.intercept_ == pytest.approx(0.8)
    np.testing.assert_allclose(model.predict([1, 2]), [2.1, 3.4])
    assert model.loss_history_ == pytest.approx([1.685])


def test_first_update_multiple_features():
    """Check that each feature gets its own weight update."""
    X = [[1, 2], [0, -1], [3, 1]]
    y = [3, 5, 2]

    model = LinearRegression()
    model.train(X, y, solver="gradient_descent", learning_rate=0.15, epochs=1)

    # From zero, the first update uses 2 * learning_rate / n_samples = 0.1.
    np.testing.assert_allclose(model.coefficients_, [0.9, 0.3])
    assert model.intercept_ == pytest.approx(1.0)


def test_convergence_and_loss_history():
    X = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])
    y = np.array([3, 7, 8, 2, 6])

    model = LinearRegression()
    model.train(X, y, solver="gradient_descent", learning_rate=0.1, epochs=300)

    np.testing.assert_allclose(model.coefficients_, [2, -3])
    assert model.intercept_ == pytest.approx(5.2)

    assert len(model.loss_history_) == 300
    assert np.isfinite(model.loss_history_).all()
    assert model.loss_history_[-1] < model.loss_history_[0]

    final_mse = np.mean((model.predict(X) - y) ** 2)

    assert model.loss_history_[-1] == pytest.approx(final_mse)


def test_retraining_starts_fresh():
    model = LinearRegression()

    model.train([1, 2], [3, 5], solver="gradient_descent", epochs=10)
    model.train([1, 2], [3, 5], solver="gradient_descent", learning_rate=0.1, epochs=1)

    assert model.loss_history_ == pytest.approx([1.685])
    np.testing.assert_allclose(model.predict([1, 2]), [2.1, 3.4])

    model.train([1, 2], [3, 5], solver="least_squares")

    assert model.loss_history_ == []
    np.testing.assert_allclose(model.predict([3]), [7])


@pytest.mark.parametrize(
    "rate", [0, -0.1, np.nan, np.inf, -np.inf, True, "0.1", None, 10**400]
)
def test_invalid_learning_rate(rate):
    model = LinearRegression()

    with pytest.raises(InvalidParameterError, match="learning_rate"):
        model.train([1, 2], [3, 5], solver="gradient_descent", learning_rate=rate)


@pytest.mark.parametrize("epochs", [0, -1, 2.5, 2.0, True, "10", None, np.nan])
def test_invalid_epochs(epochs):
    model = LinearRegression()

    with pytest.raises(InvalidParameterError, match="epochs"):
        model.train([1, 2], [3, 5], solver="gradient_descent", epochs=epochs)


@pytest.mark.parametrize("rate", [10.0, 1e308])
def test_overflow_preserves_previous_model(rate):
    model = LinearRegression()
    model.train([1, 2], [3, 5], solver="gradient_descent", epochs=5)

    before = model.predict([3])
    history = model.loss_history_.copy()

    with pytest.raises(FloatingPointError, match="epoch"):
        model.train(
            [[1, 2], [3, 4]],
            [5, 6],
            solver="gradient_descent",
            learning_rate=rate,
            epochs=500,
        )

    assert model.n_features_ == 1
    assert model.loss_history_ == history
    np.testing.assert_allclose(model.predict([3]), before)
