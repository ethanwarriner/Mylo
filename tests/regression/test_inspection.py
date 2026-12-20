import re

import numpy as np
import pytest

from mylo.exceptions import FeatureMismatchError, InvalidParameterError, NotTrainedError
from mylo.regression import LinearRegression


@pytest.mark.parametrize("solver", ["least_squares", "gradient_descent"])
def test_inspection_preserves_model(solver, capsys):
    model = LinearRegression()
    X = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    model.train(X, [-7, -3, -2, -8], solver=solver, learning_rate=0.1, epochs=300)
    assert capsys.readouterr().out == ""

    rows = [[2, 1], [-2, -4]]
    weights = model.coefficients_.copy()
    bias = model.intercept_
    losses = model.loss_history_.copy()

    # Explain the second row before calling predict().
    model.explain(rows, sample_index=1)
    explanation = capsys.readouterr().out
    assert "-4.0000 + 12.0000 - 5.0000" in explanation
    result = float(explanation.split("Final Prediction")[-1].strip())

    model.summary()
    summary = capsys.readouterr().out
    assert "2.0000(x1) - 3.0000(x2) - 5.0000" in summary
    assert ("Final MSE" in summary) == (solver == "gradient_descent")

    model.show_shapes(rows, show_math=True)
    assert "(2, 2) @ (2,) + scalar → (2,)" in capsys.readouterr().out

    np.testing.assert_array_equal(model.coefficients_, weights)
    assert model.intercept_ == bias
    assert model.loss_history_ == losses
    predictions = model.predict(rows)
    np.testing.assert_allclose(predictions, [-4, 3])
    assert result == pytest.approx(predictions[1], abs=0.00005)


def test_shapes_and_default_explanation(capsys):
    model = LinearRegression()
    model.train([1, 2, 3], [[3], [5], [7]])
    model.show_shapes([4, 5])
    output = capsys.readouterr().out
    assert "(3,) → (3, 1)" in output
    assert "(3, 1) → (3,)" in output
    assert "(2,) → (2, 1)" in output
    assert "Prediction Math" not in output

    model.explain([4, 5])
    assert capsys.readouterr().out.strip().endswith("9.0000")


def test_named_features(capsys):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"Height": [0, 1, 0], "Age": [0, 0, 1]})
    model = LinearRegression()
    model.train(X, [5, 7, 2])

    model.explain(X)
    assert "2.0000(Height) - 3.0000(Age)" in capsys.readouterr().out
    with pytest.raises(FeatureMismatchError):
        model.explain(X[["Age", "Height"]])


@pytest.mark.parametrize(
    "epochs, interval, expected",
    [(25, 7, [1, 7, 14, 21, 25]), (5, 10, [1, 5]), (4, 2, [1, 2, 4]), (1, 1, [1])],
)
def test_training_progress(epochs, interval, expected, capsys):
    model = LinearRegression()
    X, y = [1, 2, 3], [3, 5, 7]
    model.train(X, y, solver="gradient_descent", epochs=epochs)
    assert capsys.readouterr().out == ""
    losses = model.loss_history_.copy()
    predictions = model.predict(X)

    model.train(
        X,
        y,
        solver="gradient_descent",
        epochs=epochs,
        show_progress=True,
        progress_interval=interval,
    )
    output = capsys.readouterr().out
    rows = re.findall(rf"^(\d+)/{epochs}\s+(\S+)", output, re.MULTILINE)
    assert [int(epoch) for epoch, _ in rows] == expected
    for epoch, loss in rows:
        assert float(loss) == pytest.approx(losses[int(epoch) - 1], abs=0.0000005)

    assert len(model.loss_history_) == epochs
    assert model.loss_history_ == losses
    np.testing.assert_allclose(model.predict(X), predictions)
    model.train(X, y)
    assert model.loss_history_ == []


def test_inspection_requires_training():
    model = LinearRegression()
    with pytest.raises(NotTrainedError):
        model.summary()
    with pytest.raises(NotTrainedError):
        model.show_shapes()
    with pytest.raises(NotTrainedError):
        model.explain([1])


@pytest.mark.parametrize("index", [-1, 2, True, 0.5, "1"])
def test_invalid_sample_index(index):
    model = LinearRegression()
    model.train([1, 2], [3, 5])
    with pytest.raises(InvalidParameterError):
        model.explain([3, 4], sample_index=index)


def test_invalid_show_math():
    model = LinearRegression()
    model.train([1, 2], [3, 5])
    with pytest.raises(InvalidParameterError, match="show_math"):
        model.show_shapes(show_math="yes")


@pytest.mark.parametrize(
    "option, value",
    [
        ("show_progress", "yes"),
        ("show_progress", 1),
        ("progress_interval", 0),
        ("progress_interval", -1),
        ("progress_interval", 1.5),
        ("progress_interval", True),
    ],
)
def test_invalid_progress_options(option, value):
    model = LinearRegression()
    with pytest.raises(InvalidParameterError, match=option):
        model.train([1, 2], [3, 5], solver="gradient_descent", **{option: value})


def test_show_shapes_uses_training_data_when_X_is_omitted(capsys):
    model = LinearRegression()
    model.train([1, 2, 3], [3, 5, 7])

    model.show_shapes(show_math=True)
    output = capsys.readouterr().out

    assert "Prediction Data" not in output
    assert "Prediction Math (training data)" in output
    assert "(3, 1) @ (1,) + scalar → (3,)" in output
