"""Check classification metrics with small examples that can be verified by hand."""

import numpy as np
import pytest

from mylo.exceptions import (
    InvalidParameterError,
    InvalidShapeError,
    UndefinedMetricWarning,
)
from mylo.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

SCORES = (precision_score, recall_score, f1_score)
METRICS = (accuracy_score, confusion_matrix, *SCORES)

# An unexpected warning, even about a different class, should fail the test.
pytestmark = pytest.mark.filterwarnings("error")


# Binary and multiclass scores


def test_binary_metrics():
    """One missed positive lowers recall, but both positive predictions are correct."""
    actual = [1, 0, 1, 1, 0]
    predicted = [1, 0, 0, 1, 0]

    accuracy = accuracy_score(actual, predicted)
    matrix = confusion_matrix(actual, predicted)

    assert type(accuracy) is float
    assert accuracy == pytest.approx(4 / 5)
    assert matrix.dtype == np.int64
    np.testing.assert_array_equal(matrix, [[2, 0], [1, 2]])
    np.testing.assert_allclose(precision_score(actual, predicted), [2 / 3, 1])
    np.testing.assert_allclose(recall_score(actual, predicted), [1, 2 / 3])
    np.testing.assert_allclose(f1_score(actual, predicted), [0.8, 0.8])


def test_multiclass_metrics():
    """Rows count actual classes and columns count predictions in sorted order."""
    actual = ["Dog", "Cat", "Bird", "Cat", "Bird", "Bird"]
    predicted = ["Dog", "Dog", "Bird", "Cat", "Cat", "Bird"]

    matrix = confusion_matrix(actual, predicted)
    np.testing.assert_array_equal(matrix, [[2, 1, 0], [0, 1, 1], [0, 0, 1]])
    assert accuracy_score(actual, predicted) == pytest.approx(4 / 6)

    np.testing.assert_allclose(precision_score(actual, predicted), [1, 1 / 2, 1 / 2])
    np.testing.assert_allclose(recall_score(actual, predicted), [2 / 3, 1 / 2, 1])
    np.testing.assert_allclose(f1_score(actual, predicted), [4 / 5, 1 / 2, 2 / 3])

    assert precision_score(actual, predicted, positive_label="Dog") == 0.5
    assert recall_score(actual, predicted, positive_label="Dog") == 1
    assert f1_score(actual, predicted, positive_label="Dog") == pytest.approx(2 / 3)


@pytest.mark.parametrize("first, second", [(-7, 9), (1, 2), (False, True), ("01", "1")])
def test_positive_label_selects_by_value(first, second):
    actual = [first, first, second]
    predicted = [first, second, second]

    assert precision_score(actual, predicted, positive_label=first) == 1
    assert precision_score(actual, predicted, positive_label=second) == 0.5
    assert recall_score(actual, predicted, positive_label=first) == 0.5
    assert f1_score(actual, predicted, positive_label=second) == pytest.approx(2 / 3)


def test_custom_order_includes_predicted_only_and_unused_classes():
    order = np.array(["dog", "cat", "bird"])
    matrix = confusion_matrix(["dog", "dog"], ["cat", "dog"], labels=order)

    np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(order, ["dog", "cat", "bird"])


def test_single_class_returns_array_unless_selected():
    np.testing.assert_array_equal(confusion_matrix(["a"], ["a"]), [[1]])

    for score in SCORES:
        np.testing.assert_array_equal(score(["a"], ["a"]), [1.0], strict=True)
        result = score(["a"], ["a"], positive_label="a")
        assert type(result) is float
        assert result == 1.0


# Zero and undefined scores


def test_all_predictions_wrong_gives_zero_without_warnings():
    for score in SCORES:
        np.testing.assert_array_equal(score([0, 1], [1, 0]), [0, 0])


def test_missing_predictions_make_precision_undefined():
    actual = [0, 1, 2]
    predicted = [0, 0, 0]

    with pytest.warns(UndefinedMetricWarning, match="Precision") as caught:
        result = precision_score(actual, predicted)

    assert len(caught) == 2
    assert "class 1" in str(caught[0].message)
    assert "class 2" in str(caught[1].message)
    np.testing.assert_allclose(result, [1 / 3, np.nan, np.nan])
    np.testing.assert_allclose(recall_score(actual, predicted), [1, 0, 0])
    np.testing.assert_allclose(f1_score(actual, predicted), [0.5, 0, 0])

    assert precision_score(actual, predicted, positive_label=0) == pytest.approx(1 / 3)
    with pytest.warns(UndefinedMetricWarning, match="class 2") as selected:
        assert np.isnan(precision_score(actual, predicted, positive_label=2))
    assert len(selected) == 1


def test_missing_actual_samples_make_recall_undefined():
    actual = ["a", "a"]
    predicted = ["a", "b"]

    with pytest.warns(UndefinedMetricWarning, match="Recall.*'b'"):
        result = recall_score(actual, predicted)

    np.testing.assert_allclose(result, [0.5, np.nan])
    np.testing.assert_allclose(precision_score(actual, predicted), [1, 0])
    np.testing.assert_allclose(f1_score(actual, predicted), [2 / 3, 0])

    assert recall_score(actual, predicted, positive_label="a") == 0.5
    with pytest.warns(UndefinedMetricWarning, match="Recall.*'b'"):
        assert np.isnan(recall_score(actual, predicted, positive_label="b"))


# Parameter and target validation


@pytest.mark.parametrize("score", SCORES)
def test_positive_label_must_be_known_and_keyword_only(score):
    with pytest.raises(InvalidParameterError, match="positive_label"):
        score([0, 1], [0, 0], positive_label=2)

    with pytest.raises(TypeError):
        score([0, 1], [0, 1], 1)


@pytest.mark.parametrize("invalid", [True, "1", np.inf, np.nan, [1], {"value": 1}])
def test_invalid_positive_label(invalid):
    with pytest.raises(InvalidParameterError, match="positive_label"):
        precision_score([0, 1], [0, 0], positive_label=invalid)


@pytest.mark.parametrize(
    "order",
    [
        [],
        [0, 1, 1],
        [0],
        [1],
        [[0], [1]],
        "01",
        [0, np.nan],
        [0, "1"],
        [False, True],
        ["0", "1"],
        [0, None],
    ],
)
def test_invalid_class_order(order):
    with pytest.raises(InvalidParameterError, match="labels"):
        confusion_matrix([0], [1], labels=order)


@pytest.mark.parametrize("metric", METRICS)
def test_metrics_reject_mismatched_samples_and_label_types(metric):
    with pytest.raises(InvalidShapeError):
        metric([0], [0, 1])

    with pytest.raises(ValueError):
        metric([1], ["1"])


# Numerical precision and input handling


def test_large_integer_and_nearby_float_remain_distinct():
    """Rounding the integer to a float would make a wrong prediction look correct."""
    integer = 2**53 + 1
    nearby = float(2**53)

    assert accuracy_score([integer], [nearby]) == 0.0

    np.testing.assert_array_equal(
        confusion_matrix([integer], [nearby]), [[0, 0], [1, 0]]
    )

    assert recall_score([integer], [nearby], positive_label=integer) == 0.0
    assert precision_score([integer], [nearby], positive_label=nearby) == 0.0

    with pytest.raises(InvalidParameterError):
        confusion_matrix([integer], [nearby], labels=[nearby])


def test_column_vectors_and_numpy_inputs_are_unchanged():
    actual = np.array([[10], [20], [10]])
    predicted = np.array([10, 10, 20])
    actual.setflags(write=False)
    predicted.setflags(write=False)

    assert accuracy_score(actual, predicted) == pytest.approx(1 / 3)

    np.testing.assert_array_equal(confusion_matrix(actual, predicted), [[1, 1], [1, 0]])

    for score in SCORES:
        np.testing.assert_allclose(score(actual, predicted), [0.5, 0.0])

    np.testing.assert_array_equal(actual, [[10], [20], [10]])
    np.testing.assert_array_equal(predicted, [10, 10, 20])


# Optional pandas support


def test_pandas_inputs_preserve_indexes_and_numeric_looking_strings():
    pd = pytest.importorskip("pandas")

    actual = pd.DataFrame({"label": ["01", "1", "1"]}, index=[7, 3, 4])
    predicted = pd.Series(["01", "01", "1"], index=actual.index, dtype="string")

    original = actual.copy()

    np.testing.assert_array_equal(confusion_matrix(actual, predicted), [[1, 0], [1, 1]])

    assert precision_score(actual, predicted, positive_label="01") == 0.5
    assert accuracy_score(actual, predicted) == pytest.approx(2 / 3)

    pd.testing.assert_frame_equal(actual, original)

    for metric in METRICS:
        with pytest.raises(InvalidShapeError, match="row labels"):
            metric(actual, predicted.iloc[::-1])

    with pytest.raises(ValueError):
        recall_score(actual, predicted.mask(predicted == "1"))
