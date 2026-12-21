"""Tests for KNearestNeighbors inspection methods."""

from copy import deepcopy

import numpy as np
import pytest

from mylo.classification import KNearestNeighbors
from mylo.exceptions import NotTrainedError


@pytest.fixture
def model():
    return KNearestNeighbors()


def _summary_lines(model, capsys):
    assert model.summary() is None
    output = capsys.readouterr().out
    return [" ".join(line.split()) for line in output.splitlines()]


def test_summary_requires_training(model, capsys):
    with pytest.raises(NotTrainedError):
        model.summary()

    assert capsys.readouterr().out == ""


def test_summary_before_first_prediction(model, capsys):
    model.train([[1, 2], [3, 4], [5, 6], [7, 8]], [0, 0, 1, 1])
    lines = _summary_lines(model, capsys)

    assert "K-Nearest Neighbors - Summary" in lines
    assert "Training samples 4" in lines
    assert "Input features 2" in lines
    assert "Unique classes 2" in lines
    assert "Neighbors (k) 3" in lines
    assert "Distance metric Euclidean" in lines
    assert "Voting strategy Uniform" in lines
    assert "x1" in lines
    assert "x2" in lines
    assert "Instance-based learning" in lines


def test_summary_named_features_and_custom_configuration(model, capsys):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"Weight": [4.5, 6.0, 0.3], "Height": [25, 35, 12]})
    model.train(
        X, ["Cat", "Dog", "Bird"], k=1, metric="manhattan", voting="inverse_distance"
    )
    lines = _summary_lines(model, capsys)

    assert "Neighbors (k) 1" in lines
    assert "Distance metric Manhattan" in lines
    assert "Voting strategy Inverse Distance" in lines
    assert "x1 Weight" in lines
    assert "x2 Height" in lines


def test_summary_class_distribution(model, capsys):
    model.train([1, 2, 3, 4, 5, 6], ["Dog", "Cat", "Bird", "Cat", "Dog", "Cat"])
    lines = _summary_lines(model, capsys)

    start = lines.index("Class Samples Percentage") + 1
    assert lines[start : start + 3] == [
        "Bird 1 16.67%",
        "Cat 3 50.00%",
        "Dog 2 33.33%",
    ]
    assert "Total 6 100.00%" in lines


def test_summary_reflects_retraining(model, capsys):
    model.train([1, 2, 3], ["Cat", "Dog", "Bird"])
    model.train([1, 2, 3, 4], [20, 10, 20, 20], k=2)
    lines = _summary_lines(model, capsys)

    assert "Unique classes 2" in lines
    assert "Neighbors (k) 2" in lines
    assert "10 1 25.00%" in lines
    assert "20 3 75.00%" in lines
    assert "Cat" not in " ".join(lines)


def test_summary_limits_output_and_preserves_totals(model, capsys):
    X = np.zeros((24, 22))
    model.train(X, np.arange(24))
    lines = _summary_lines(model, capsys)

    assert "x20" in lines
    assert "x21" not in lines
    assert "Features omitted: 2" in lines
    assert "19 1 4.17%" in lines
    assert "20 1 4.17%" not in lines
    assert "(Remaining classes) 4 16.67%" in lines
    assert "Total 24 100.00%" in lines


def test_summary_preserves_model_state(model, capsys):
    model.train([0.5, 2, 4], ["Cat", "Dog", "Dog"], voting="inverse_distance")
    queries = [[0], [2]]
    predictions = model.predict(queries)
    probabilities = model.predict_proba(queries)
    state = deepcopy(vars(model))

    _summary_lines(model, capsys)

    np.testing.assert_equal(vars(model), state)
    np.testing.assert_array_equal(model.predict(queries), predictions)
    np.testing.assert_allclose(model.predict_proba(queries), probabilities)
