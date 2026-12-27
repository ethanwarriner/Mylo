"""Check the numbers and decisions shown by logistic regression inspection."""

from copy import deepcopy

import numpy as np
import pytest

from mylo.classification import LogisticRegression
from mylo.exceptions import (
    FeatureMismatchError,
    InvalidParameterError,
    InvalidShapeError,
    NotTrainedError,
)


@pytest.fixture
def model():
    model = LogisticRegression()
    model.train(
        [[1, 0], [0, 2], [3, 1]],
        ["no", "yes", "yes"],
        learning_rate=0.6,
        epochs=1,
        threshold=0.8,
    )
    return model


# Model summary


def test_summary_shows_the_trained_model(model, capsys):
    assert model.summary() is None
    output = " ".join(capsys.readouterr().out.split())

    for item in (
        "Training samples 3",
        "Input features 2",
        "['no', 'yes']",
        "Learning rate 0.6",
        "Epochs 1",
        "Decision threshold 0.8",
        "x1 0.2",
        "x2 0.3",
        "Intercept 0.1",
        f"Final loss {model.loss_history_[-1]:.6g}",
    ):
        assert item in output


# Shape inspection


def test_shapes_show_reshaping_and_skip_prediction(capsys, monkeypatch):
    model = LogisticRegression()
    model.train([-1, 0, 1], [[0], [0], [1]], epochs=2)

    def unexpected_call(*args):
        pytest.fail("Shape inspection should not make predictions.")

    monkeypatch.setattr(model, "_prediction_steps", unexpected_call)

    assert model.show_shapes([2, 3], show_math=True) is None

    output = " ".join(capsys.readouterr().out.split())

    for item in (
        "(3,) → (3, 1)",
        "(3, 1) → (3,)",
        "Coefficients (1,)",
        "Intercept () (scalar)",
        "Errors (3,)",
        "(1, 3) @ (3,) → (1,)",
        "(2, 1) @ (1,) + scalar → (2,)",
        "Sigmoid (2,)",
        "Probabilities (2, 2)",
        "Predictions (2,)",
    ):
        assert item in output


def test_shapes_default_to_training_rows_and_accept_one_query(model, capsys):
    model.show_shapes()
    output = " ".join(capsys.readouterr().out.split())

    assert "Probabilities (3, 2)" in output
    assert "Training Math" not in output

    model.show_shapes([3, 1])
    output = " ".join(capsys.readouterr().out.split())

    assert "(2,) → (1, 2)" in output
    assert "Predictions (1,)" in output


# Prediction explanations


def test_explanation_matches_the_selected_row(model, capsys):
    X = [[1, 0], [3, 1]]

    assert model.explain(X, sample_index=np.int64(1)) is None

    output = " ".join(capsys.readouterr().out.split())

    assert "Sample 1 [3.0, 1.0]" in output
    assert "x1 3 × 0.2 = 0.6" in output
    assert "x2 1 × 0.3 = 0.3" in output
    assert "Logit = 0.9 + (0.1) = 1" in output
    assert "sigmoid(1) = 1 / (1 + exp(-1))" in output

    p0, p1 = model.predict_proba(X)[1]

    assert f"P(no) = {p0:.6g}" in output
    assert f"P(yes) = {p1:.6g} < 0.8" in output
    assert output.endswith(f"Final prediction {model.predict(X)[1]}")


@pytest.mark.parametrize(
    "threshold, expected", [(0.5, "yes"), (0.500001, "no"), (0.7, "no")]
)
def test_single_feature_threshold(threshold, expected, capsys):
    model = LogisticRegression()
    model.train([-1, 1], ["no", "yes"], epochs=1, threshold=threshold)

    model.explain([0])

    output = " ".join(capsys.readouterr().out.split())

    assert "P(yes) = 0.5" in output
    assert model.predict([0])[0] == expected
    assert output.endswith(f"Final prediction {expected}")


def test_display_rounding_does_not_change_the_decision(capsys):
    model = LogisticRegression()
    model.train([-1, 1], [0, 1], epochs=1)

    model.explain([-0.00001])

    output = capsys.readouterr().out

    assert "0.5 < 0.5" not in output
    assert f"{model.predict_proba([-0.00001])[0, 1]} < 0.5" in output


# Model state and input validation


def test_inspection_preserves_state_and_failed_retraining_preserves_shapes(model):
    before = deepcopy(vars(model))

    model.summary()
    model.show_shapes([3, 1], show_math=True)
    model.explain([3, 1])

    with pytest.raises(ValueError):
        model.train([1, 2], ["no", "no"])

    np.testing.assert_equal(vars(model), before)


@pytest.mark.parametrize(
    "method, args", [("summary", ()), ("show_shapes", ()), ("explain", ([1],))]
)
def test_training_required(method, args):
    with pytest.raises(NotTrainedError):
        getattr(LogisticRegression(), method)(*args)


@pytest.mark.parametrize("index", [-1, 1, 0.5, True, np.bool_(False)])
def test_invalid_sample_index(model, index):
    with pytest.raises(InvalidParameterError, match="sample_index"):
        model.explain([3, 1], sample_index=index)


def test_invalid_inspection_inputs(model, capsys):
    with pytest.raises(InvalidParameterError, match="show_math"):
        model.show_shapes(show_math=1)

    for inspect in (model.show_shapes, model.explain):
        with pytest.raises(FeatureMismatchError):
            inspect([[1]])

        with pytest.raises(InvalidShapeError):
            inspect([])

        with pytest.raises(ValueError):
            inspect([1, np.nan])

    assert capsys.readouterr().out == ""


# Optional pandas support


def test_named_features_and_positional_selection(model, capsys):
    pd = pytest.importorskip("pandas")

    X = pd.DataFrame({"water": [0, 1], "warmth": [1, 0]}, index=[10, 20])

    model.train(X, [False, True], epochs=2)
    model.explain(X, sample_index=1)

    output = " ".join(capsys.readouterr().out.split())

    assert "water 1 ×" in output
    assert "warmth 0 ×" in output

    with pytest.raises(FeatureMismatchError):
        model.explain(X[["warmth", "water"]])
