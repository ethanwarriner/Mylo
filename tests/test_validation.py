"""Tests for Mylo's shared input validators."""

import numpy as np
import pytest

from mylo._validation import (
    get_feature_names,
    validate_classification_targets,
    validate_classification_y,
    validate_regression_targets,
    validate_regression_y,
    validate_X,
    validate_X_y,
)
from mylo.exceptions import FeatureMismatchError, InvalidShapeError

# Feature matrix validation


@pytest.mark.parametrize(
    "X, expected",
    [
        ([[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        ([[1.5, 2.5], [3.5, 4.5]], [[1.5, 2.5], [3.5, 4.5]]),
        ([["1", "2"], ["3", "4"]], [[1, 2], [3, 4]]),
        (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
    ],
    ids=["integers", "decimals", "numeric-strings", "numpy-array"],
)
def test_validate_X_valid_inputs(X, expected):
    result = validate_X(X)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    assert result.ndim == 2
    assert result.shape == (2, 2)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("X", [5, [[[1, 2]]]], ids=["scalar", "3d-array"])
def test_validate_X_rejects_invalid_dimensions(X):
    with pytest.raises(InvalidShapeError, match="1D or 2D"):
        validate_X(X)


@pytest.mark.parametrize(
    "X",
    [[], [[]], [[], []], np.empty((0, 3))],
    ids=["empty-list", "one-empty-row", "two-empty-rows", "zero-rows"],
)
def test_validate_X_rejects_empty_inputs(X):
    with pytest.raises(InvalidShapeError, match="empty"):
        validate_X(X)


@pytest.mark.parametrize(
    "X",
    [[1, "hello", 3], [[1, 2], [3]], [1, {}, 3]],
    ids=["text", "unequal-row-lengths", "dictionary"],
)
def test_validate_X_rejects_invalid_inputs(X):
    with pytest.raises(ValueError, match="convertible to a number"):
        validate_X(X)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_validate_X_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="finite"):
        validate_X([[1, 2], [3, value]])


@pytest.mark.parametrize(
    "n_samples, n_features, expected",
    [
        (None, None, [[1], [2], [3]]),
        (1, None, [[1, 2, 3]]),
        (3, None, [[1], [2], [3]]),
        (None, 1, [[1], [2], [3]]),
        (None, 3, [[1, 2, 3]]),
        (1, 3, [[1, 2, 3]]),
        (3, 1, [[1], [2], [3]]),
    ],
)
def test_validate_X_reshapes_flat_input(n_samples, n_features, expected):
    result = validate_X([1, 2, 3], n_samples=n_samples, n_features=n_features)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "X, expected",
    [
        ([5], [[5]]),
        ([[1, 2, 3]], [[1, 2, 3]]),
        ([[1], [2], [3]], [[1], [2], [3]]),
    ],
    ids=["single-value", "explicit-row", "explicit-column"],
)
def test_validate_X_single_value_and_explicit_shapes(X, expected):
    np.testing.assert_array_equal(validate_X(X), expected)


@pytest.mark.parametrize(
    "X",
    [[1, 2, 3], [[1, 2], [3, 4], [5, 6]]],
    ids=["flat-input", "matrix"],
)
def test_validate_X_rejects_sample_mismatch(X):
    with pytest.raises(InvalidShapeError, match="Expected 2 samples, but received 3"):
        validate_X(X, n_samples=2)


@pytest.mark.parametrize(
    "X, n_samples, received",
    [
        ([1, 2, 3], None, 3),
        ([[1, 2, 3], [4, 5, 6]], None, 3),
        ([1, 2, 3], 1, 3),
        ([1, 2, 3], 3, 1),
    ],
    ids=["flat-input", "matrix", "one-sample", "three-samples"],
)
def test_validate_X_rejects_feature_mismatch(X, n_samples, received):
    message = f"Expected 2 features, but received {received}"

    with pytest.raises(FeatureMismatchError, match=message):
        validate_X(X, n_samples=n_samples, n_features=2)


def test_validate_X_preserves_original_input():
    X = np.array([1.0, 2.0, 3.0])
    original = X.copy()

    result = validate_X(X, n_samples=1)

    assert result.shape == (1, 3)
    np.testing.assert_array_equal(X, original)


# Regression target validation


@pytest.mark.parametrize(
    "y, expected",
    [
        ([1, 2, 3], [1, 2, 3]),
        ([1.5, 2.5, 3.5], [1.5, 2.5, 3.5]),
        (["1", "2", "3"], [1, 2, 3]),
        (np.array([1, 2, 3]), [1, 2, 3]),
        ([5], [5]),
        ([-2, 0, 3], [-2, 0, 3]),
    ],
    ids=[
        "integers",
        "decimals",
        "numeric-strings",
        "numpy-array",
        "single-target",
        "negative-and-zero",
    ],
)
def test_validate_regression_y_valid_inputs(y, expected):
    result = validate_regression_y(y)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    assert result.ndim == 1
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "y, expected",
    [
        ([[1], [2], [3]], [1, 2, 3]),
        ([[5]], [5]),
        (np.array([[1.5], [2.5]]), [1.5, 2.5]),
    ],
    ids=["column-vector", "single-value", "numpy-column"],
)
def test_validate_regression_y_reshapes_column_vectors(y, expected):
    result = validate_regression_y(y)

    assert result.ndim == 1
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "y",
    [5, [[1, 2, 3]], [[1, 2], [3, 4]], [[[1]]]],
    ids=["scalar", "row-vector", "multiple-targets", "3d-array"],
)
def test_validate_regression_y_rejects_invalid_dimensions(y):
    with pytest.raises(InvalidShapeError):
        validate_regression_y(y)


@pytest.mark.parametrize(
    "y",
    [[], [[]], [[], []], np.empty((0, 1))],
    ids=["empty-list", "empty-row", "empty-columns", "empty-column-vector"],
)
def test_validate_regression_y_rejects_empty_inputs(y):
    with pytest.raises(InvalidShapeError):
        validate_regression_y(y)


@pytest.mark.parametrize(
    "y",
    [[1, "hello", 3], ["cat", "dog", "bird"], [1, {}, 3], [[1, 2], [3]]],
    ids=["mixed-types", "categorical", "dictionary", "ragged-array"],
)
def test_validate_regression_y_rejects_invalid_values(y):
    with pytest.raises(ValueError):
        validate_regression_y(y)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_validate_regression_y_rejects_non_finite_values(value):
    with pytest.raises(ValueError):
        validate_regression_y([1, value, 3])


@pytest.mark.parametrize(
    "y, n_samples",
    [([1, 2, 3], 3), ([[1], [2], [3]], 3), ([5], 1)],
    ids=["flat-vector", "column-vector", "single-target"],
)
def test_validate_regression_y_accepts_matching_samples(y, n_samples):
    result = validate_regression_y(y, n_samples=n_samples)

    assert result.shape == (n_samples,)


@pytest.mark.parametrize(
    "y, n_samples",
    [([1, 2, 3], 2), ([1, 2], 3), ([[1], [2], [3]], 4)],
    ids=["too-many-targets", "too-few-targets", "column-mismatch"],
)
def test_validate_regression_y_rejects_sample_mismatch(y, n_samples):
    with pytest.raises(InvalidShapeError):
        validate_regression_y(y, n_samples=n_samples)


def test_validate_regression_y_preserves_original_input():
    y = np.array([[1.0], [2.0], [3.0]])
    original = y.copy()

    result = validate_regression_y(y)

    assert result.shape == (3,)
    np.testing.assert_array_equal(y, original)


# Classification target validation


@pytest.mark.parametrize(
    "y, expected",
    [
        ([0, 1, 0], [0, 1, 0]),
        ([1, 2, 3], [1, 2, 3]),
        (["cat", "dog", "cat"], ["cat", "dog", "cat"]),
        ([True, False, True], [True, False, True]),
        ([1, 1, 1], [1, 1, 1]),
        (np.array([0, 1, 2]), [0, 1, 2]),
        (["red", "green", "blue"], ["red", "green", "blue"]),
        (["001", "002"], ["001", "002"]),
    ],
    ids=[
        "binary",
        "multiclass",
        "string-labels",
        "boolean-labels",
        "single-class",
        "numpy-array",
        "categorical",
        "numeric-strings",
    ],
)
def test_validate_classification_y_valid_inputs(y, expected):
    result = validate_classification_y(y)

    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    assert result.dtype.kind == np.asarray(expected).dtype.kind
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "y, expected",
    [
        ([[0], [1], [0]], [0, 1, 0]),
        ([["cat"], ["dog"]], ["cat", "dog"]),
        ([[1]], [1]),
    ],
    ids=["numerical-column", "string-column", "single-label"],
)
def test_validate_classification_y_reshapes_column_vectors(y, expected):
    result = validate_classification_y(y)

    assert result.ndim == 1
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "y",
    [5, "cat", [[1, 2, 3]], [[1, 2], [3, 4]], [[[1]]]],
    ids=[
        "numerical-scalar",
        "string-scalar",
        "row-vector",
        "multiple-labels",
        "3d-array",
    ],
)
def test_validate_classification_y_rejects_invalid_dimensions(y):
    with pytest.raises(InvalidShapeError):
        validate_classification_y(y)


@pytest.mark.parametrize(
    "y",
    [[], [[]], [[], []], np.empty((0, 1))],
    ids=["empty-list", "empty-row", "empty-columns", "empty-column-vector"],
)
def test_validate_classification_y_rejects_empty_inputs(y):
    with pytest.raises(InvalidShapeError):
        validate_classification_y(y)


@pytest.mark.parametrize(
    "y",
    [
        [1, "cat", 3],
        ["dog", 1, "cat"],
        [1, None, 3],
        ["cat", None, "dog"],
        [1, {}, 3],
    ],
    ids=[
        "mixed-numerical",
        "mixed-categorical",
        "missing-numerical",
        "missing-categorical",
        "unsupported-type",
    ],
)
def test_validate_classification_y_rejects_invalid_labels(y):
    with pytest.raises(ValueError):
        validate_classification_y(y)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_validate_classification_y_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="NaN or infinity"):
        validate_classification_y([0, value, 1])


@pytest.mark.parametrize("value", ["", "   ", "\t", "\n"])
def test_validate_classification_y_rejects_blank_labels(value):
    with pytest.raises(ValueError, match="empty or whitespace"):
        validate_classification_y(["cat", value, "dog"])


@pytest.mark.parametrize(
    "y, n_samples",
    [([0, 1, 0], 3), (["cat", "dog"], 2), ([[0], [1]], 2)],
)
def test_validate_classification_y_accepts_matching_samples(y, n_samples):
    result = validate_classification_y(y, n_samples=n_samples)

    assert result.shape == (n_samples,)


@pytest.mark.parametrize(
    "y, n_samples",
    [([0, 1, 0], 2), (["cat", "dog"], 3), ([[0], [1]], 4)],
)
def test_validate_classification_y_rejects_sample_mismatch(y, n_samples):
    with pytest.raises(InvalidShapeError):
        validate_classification_y(y, n_samples=n_samples)


def test_validate_classification_y_preserves_original_input():
    y = np.array([["cat"], ["dog"], ["cat"]])
    original = y.copy()

    result = validate_classification_y(y)

    assert result.shape == (3,)
    np.testing.assert_array_equal(y, original)


@pytest.mark.parametrize("y", [[True, 1], [1 + 2j], [[1], [2, 3]]])
def test_reject_ambiguous_labels(y):
    with pytest.raises(ValueError):
        validate_classification_y(y)


def test_large_label_is_not_rounded():
    labels = [2**53 + 1, 1.5]

    assert validate_classification_y(labels).tolist() == labels


@pytest.mark.parametrize("validate", [validate_X, validate_regression_y])
def test_reject_complex_values(validate):
    with pytest.raises(ValueError):
        validate(np.array([2 + 3j]))


# Paired training data validation


@pytest.mark.parametrize(
    "task, y, expected_shape",
    [
        ("regression", [10], (1, 3)),
        ("regression", [[1], [2], [3]], (3, 1)),
        ("classification", ["cat"], (1, 3)),
        ("classification", ["cat", "dog", "cat"], (3, 1)),
    ],
)
def test_paired_validation_uses_target_count(task, y, expected_shape):
    features, targets = validate_X_y([1, 2, 3], y, task=task)

    assert features.shape == expected_shape
    assert targets.shape == (expected_shape[0],)
    np.testing.assert_array_equal(features.ravel(), [1, 2, 3])
    np.testing.assert_array_equal(targets, np.ravel(y))


def test_training_rejects_incompatible_lengths():
    with pytest.raises(InvalidShapeError, match="samples"):
        validate_X_y([1, 2, 3], [10, 20], task="regression")


def test_training_rejects_unknown_task():
    with pytest.raises(ValueError, match="task"):
        validate_X_y([1], [2], task="unknown")


# Metric target validation


def test_regression_targets_prevent_accidental_broadcasting():
    actual, predicted = validate_regression_targets([[3], [7], [9]], [2, 8, 9])

    assert actual.dtype == predicted.dtype == np.float64
    np.testing.assert_array_equal(actual - predicted, [1, -1, 0])


@pytest.mark.parametrize(
    "actual, predicted",
    [
        (["cat", "dog"], [["dog"], ["bird"]]),
        ([True, False], [True, True]),
        ([0, 1], [1.0, 0.0]),
    ],
)
def test_classification_targets_accept_valid_predictions(actual, predicted):
    left, right = validate_classification_targets(actual, predicted)

    np.testing.assert_array_equal(left, np.ravel(actual))
    np.testing.assert_array_equal(right, np.ravel(predicted))


@pytest.mark.parametrize(
    "actual, predicted",
    [(["1"], [1]), ([True], [1]), ([False], ["no"])],
)
def test_classification_metrics_reject_unlike_label_types(actual, predicted):
    with pytest.raises(ValueError, match="same kind"):
        validate_classification_targets(actual, predicted)


@pytest.mark.parametrize(
    "validate", [validate_regression_targets, validate_classification_targets]
)
@pytest.mark.parametrize(
    "actual, predicted",
    [
        ([], []),
        ([1, 2], [1]),
        ([1], [1, 2]),
        ([[1, 2]], [1, 2]),
        ([1, 2], [[1, 2]]),
    ],
)
def test_metrics_reject_incompatible_shapes(validate, actual, predicted):
    with pytest.raises(InvalidShapeError):
        validate(actual, predicted)


@pytest.mark.parametrize(
    "validate", [validate_regression_targets, validate_classification_targets]
)
@pytest.mark.parametrize("actual, predicted", [([np.nan], [1]), ([1], [np.inf])])
def test_metrics_check_values_on_both_sides(validate, actual, predicted):
    with pytest.raises(ValueError):
        validate(actual, predicted)


# Feature alignment


def test_unnamed_prediction_uses_position():
    assert get_feature_names([[1, 2]]) is None

    np.testing.assert_array_equal(
        validate_X([1, 2], feature_names=("a", "b")), [[1, 2]]
    )

    with pytest.raises(FeatureMismatchError):
        validate_X([[1]], feature_names=("a", "b"))


def test_feature_metadata_must_be_consistent():
    with pytest.raises(FeatureMismatchError):
        validate_X([[1, 2]], n_features=2, feature_names=("a",))


# Optional pandas support


@pytest.fixture
def pd():
    """Skip pandas-specific tests when pandas is unavailable."""
    return pytest.importorskip("pandas")


def test_dataframe_and_series_keep_their_original_order(pd):
    X = pd.DataFrame({"hours": [3, 2], "pages": [5, 6]}, index=["B", "A"])
    y = pd.Series([8, 9], index=["B", "A"])

    before_X, before_y = X.copy(), y.copy()

    features, targets = validate_X_y(X, y, task="regression")

    np.testing.assert_array_equal(features, [[3, 5], [2, 6]])
    np.testing.assert_array_equal(targets, [8, 9])
    pd.testing.assert_frame_equal(X, before_X)
    pd.testing.assert_series_equal(y, before_y)


def test_series_and_single_column_dataframe(pd):
    X = pd.Series([1, 2], index=["a", "b"])
    y = pd.DataFrame({"class": ["A", "B"]}, index=X.index)

    features, labels = validate_X_y(X, y, task="classification")

    np.testing.assert_array_equal(features, [[1], [2]])
    np.testing.assert_array_equal(labels, ["A", "B"])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_pandas_training_rejects_shuffled_indexes(pd, task):
    X = pd.DataFrame({"hours": [1, 2]}, index=["a", "b"])
    y = pd.Series([1, 2], index=["b", "a"])

    with pytest.raises(InvalidShapeError, match="row labels"):
        validate_X_y(X, y, task=task)


@pytest.mark.parametrize(
    "validate", [validate_regression_targets, validate_classification_targets]
)
def test_pandas_metrics_reject_shuffled_indexes(pd, validate):
    with pytest.raises(InvalidShapeError, match="row labels"):
        validate(pd.Series([1, 2], index=[1, 2]), pd.Series([2, 1], index=[2, 1]))


@pytest.mark.parametrize("columns", [["b", "a"], ["a", "c"], ["a"], ["a", "a"]])
def test_pandas_prediction_checks_column_names_and_order(pd, columns):
    train = pd.DataFrame([[1, 2]], columns=["a", "b"])
    names = get_feature_names(train)

    assert names == ("a", "b")

    predict = pd.DataFrame([[1] * len(columns)], columns=columns)

    with pytest.raises(FeatureMismatchError):
        validate_X(predict, feature_names=names)


def test_pandas_prediction_accepts_training_columns(pd):
    frame = pd.DataFrame({"hours": [1], "pages": [2]})

    np.testing.assert_array_equal(
        validate_X(frame, feature_names=("hours", "pages")), [[1, 2]]
    )


@pytest.mark.parametrize(
    "validate", [validate_X, validate_regression_y, validate_classification_y]
)
def test_pandas_missing_values_are_rejected(pd, validate):
    with pytest.raises(ValueError):
        validate(pd.Series([1, pd.NA], dtype="Int64"))


def test_pandas_string_labels_keep_leading_zeros(pd):
    labels = pd.Series(["01", "02"], dtype="string")

    np.testing.assert_array_equal(validate_classification_y(labels), ["01", "02"])


def test_pandas_and_list_use_positional_order(pd):
    features, targets = validate_X_y(
        pd.DataFrame({"x": [3, 2]}, index=[5, 7]), [6, 4], task="regression"
    )

    np.testing.assert_array_equal(features, [[3], [2]])
    np.testing.assert_array_equal(targets, [6, 4])
