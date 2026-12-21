import warnings

import numpy as np
import pytest

from mylo.exceptions import (
    InvalidParameterError,
    InvalidShapeError,
    MyloWarning,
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

# Fail on accidental NumPy warnings or warnings about unrelated classes.
pytestmark = pytest.mark.filterwarnings("error")


# Binary and multiclass classification


def test_binary_python_lists():
    actual = [1, 0, 1, 1, 0]
    predicted = [1, 0, 0, 1, 0]

    accuracy = accuracy_score(actual, predicted)

    assert type(accuracy) is float
    assert accuracy == pytest.approx(0.8)

    matrix = confusion_matrix(actual, predicted)

    assert matrix.dtype == np.int64

    np.testing.assert_array_equal(matrix, [[2, 0], [1, 2]])
    np.testing.assert_allclose(precision_score(actual, predicted), [2 / 3, 1])
    np.testing.assert_allclose(recall_score(actual, predicted), [1, 2 / 3])
    np.testing.assert_allclose(f1_score(actual, predicted), [0.8, 0.8])


def test_multiclass_row_and_column_orientation():
    actual = ["Bird"] * 5 + ["Cat"] * 6 + ["Dog"] * 8

    predicted = (
        ["Bird"] * 4
        + ["Cat"]
        + ["Bird"] * 2
        + ["Cat"] * 3
        + ["Dog"]
        + ["Bird"]
        + ["Cat"] * 2
        + ["Dog"] * 5
    )

    matrix = confusion_matrix(actual, predicted)

    np.testing.assert_array_equal(matrix, [[4, 1, 0], [2, 3, 1], [1, 2, 5]])

    assert matrix.sum() == 19
    assert accuracy_score(actual, predicted) == pytest.approx(12 / 19)

    for score, expected in [
        (precision_score, [4 / 7, 3 / 6, 5 / 6]),
        (recall_score, [4 / 5, 3 / 6, 5 / 8]),
        (f1_score, [8 / 12, 6 / 12, 10 / 14]),
    ]:
        np.testing.assert_allclose(score(actual, predicted), expected)

        for label, value in zip(["Bird", "Cat", "Dog"], expected, strict=True):
            result = score(actual, predicted, positive_label=label)

            assert type(result) is float
            assert result == pytest.approx(value)


# Class labels and ordering


@pytest.mark.parametrize(
    "classes", [(10, 20), (-7, 9), (1, 2), (False, True), ("01", "1")]
)
def test_selection_uses_label_value_not_position(classes):
    first, second = classes

    actual = [first, first, second]
    predicted = [first, second, second]

    assert precision_score(actual, predicted, positive_label=first) == 1
    assert precision_score(actual, predicted, positive_label=second) == 0.5
    assert recall_score(actual, predicted, positive_label=first) == 0.5
    assert f1_score(actual, predicted, positive_label=second) == pytest.approx(2 / 3)


def test_explicit_order_can_include_unused_classes():
    actual = [10, 10, 20, 30]
    predicted = [20, 20, 10, 20]
    order = np.array([30, 20, 10, 40])

    matrix = confusion_matrix(actual, predicted, labels=order)

    np.testing.assert_array_equal(
        matrix, [[0, 1, 0, 0], [0, 0, 1, 0], [0, 2, 0, 0], [0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(order, [30, 20, 10, 40])


def test_explicit_string_order_and_predicted_only_class():
    matrix = confusion_matrix(["dog", "dog"], ["cat", "dog"], labels=["dog", "cat"])

    np.testing.assert_array_equal(matrix, [[1, 1], [0, 0]])


def test_single_sample_and_single_observed_class():
    np.testing.assert_array_equal(confusion_matrix(["a"], ["a"]), [[1]])

    for score in SCORES:
        result = score(["a"], ["a"])

        assert result.shape == (1,)
        np.testing.assert_array_equal(result, [1.0])
        assert score(["a"], ["a"], positive_label="a") == 1.0


# Undefined metrics and zero scores


def test_all_predictions_wrong_are_defined_zero():
    for metric in SCORES:
        np.testing.assert_array_equal(metric([0, 1], [1, 0]), [0.0, 0.0])


def test_never_predicted_class_only_precision_is_undefined():
    actual = [0, 0, 0, 1, 1, 1]
    predicted = [0] * 6

    with pytest.warns(UndefinedMetricWarning, match="Precision.*class 1") as caught:
        result = precision_score(actual, predicted)

    assert len(caught) == 1

    np.testing.assert_allclose(result, [0.5, np.nan])
    np.testing.assert_allclose(recall_score(actual, predicted), [1, 0])
    np.testing.assert_allclose(f1_score(actual, predicted), [2 / 3, 0])

    assert precision_score(actual, predicted, positive_label=0) == 0.5

    with pytest.warns(MyloWarning, match="no samples were predicted"):
        value = precision_score(actual, predicted, positive_label=1)

    assert type(value) is float and np.isnan(value)


def test_predicted_only_class_only_recall_is_undefined():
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


def test_multiple_undefined_classes_only_warn_for_requested_scores():
    actual = [0, 1, 2]
    predicted = [0, 0, 0]

    with pytest.warns(UndefinedMetricWarning) as caught:
        result = precision_score(actual, predicted)

    assert len(caught) == 2
    assert "class 1" in str(caught[0].message)
    assert "class 2" in str(caught[1].message)

    np.testing.assert_allclose(result, [1 / 3, np.nan, np.nan])

    with pytest.warns(UndefinedMetricWarning, match="class 2") as selected:
        assert np.isnan(precision_score(actual, predicted, positive_label=2))

    assert len(selected) == 1


# Parameter validation


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("invalid", [2, True, "1", np.inf, np.nan, [1], {"value": 1}])
def test_invalid_positive_label(score, invalid):
    with pytest.raises(InvalidParameterError, match="positive_label"):
        score([0, 1], [0, 0], positive_label=invalid)


@pytest.mark.parametrize("score", SCORES)
def test_positive_label_must_be_keyword_only(score):
    with pytest.raises(TypeError):
        score([0, 1], [0, 1], 1)


@pytest.mark.parametrize(
    "order",
    [
        [],
        [1, 1, 0],
        [0],
        [1],
        [[0], [1]],
        "01",
        1,
        [0, np.nan],
        [0, "1"],
        [False, True],
        ["0", "1"],
        [0, None],
    ],
)
def test_invalid_class_order(order):
    # Both actual and predicted classes must be included.
    with pytest.raises(InvalidParameterError, match="labels"):
        confusion_matrix([0], [1], labels=order)


# Target validation


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize(
    "actual, predicted", [([], []), ([0], [0, 1]), ([[0, 1]], [0]), (1, [1])]
)
def test_invalid_target_shapes(metric, actual, predicted):
    with pytest.raises(InvalidShapeError):
        metric(actual, predicted)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize(
    "actual, predicted",
    [
        ([0, 1], [0, np.nan]),
        ([np.inf], [0]),
        (["  "], ["a"]),
        ([1, "a"], [1, 2]),
        ([1], ["1"]),
        ([True], [1]),
        ([1], [None]),
        ([1j], [1]),
    ],
)
def test_invalid_target_values(metric, actual, predicted):
    with pytest.raises(ValueError):
        metric(actual, predicted)


# Numerical stability


def test_large_integer_and_nearby_float_remain_distinct():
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


# Input preservation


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


# Verify mathematical consistency


def test_per_class_results_match_direct_one_vs_rest_counts():
    rng = np.random.default_rng(42)

    for size in (1, 2, 5, 25):
        actual = rng.integers(-3, 5, size=size)
        predicted = rng.integers(-3, 5, size=size)

        labels = np.union1d(actual, predicted)
        matrix = confusion_matrix(actual, predicted)

        assert matrix.sum() == size
        assert matrix.trace() / size == pytest.approx(accuracy_score(actual, predicted))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UndefinedMetricWarning)

            precision, recall, f1 = (score(actual, predicted) for score in SCORES)

        for i, label in enumerate(labels):
            positives = np.count_nonzero(actual == label)
            selected = np.count_nonzero(predicted == label)
            correct = np.count_nonzero((actual == label) & (predicted == label))

            assert matrix[i, i] == correct

            np.testing.assert_allclose(
                [precision[i], recall[i], f1[i]],
                [
                    correct / selected if selected else np.nan,
                    correct / positives if positives else np.nan,
                    2 * correct / (positives + selected),
                ],
            )
