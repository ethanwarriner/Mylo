"""Check the inputs Mylo accepts for training, prediction and evaluation.

pytest.mark.parametrize runs a test for each example. Stacked decorators
try every combination. pytest.raises checks for a specific error.
"""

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

# Feature matrix


@pytest.mark.parametrize(
    "X, expected",
    [
        ([[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        (np.array([[1.5, 2.5]]), [[1.5, 2.5]]),
        ([["1"], ["2"]], [[1], [2]]),
        ([5], [[5]]),
    ],
    ids=["matrix", "numpy-row", "numeric-column", "single-value"],
)
def test_validate_X_valid_inputs(X, expected):
    """Convert features to float64 while keeping explicit rows and columns."""
    result = validate_X(X)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    assert result.ndim == 2
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "n_samples, n_features, expected",
    [
        (None, None, [[1], [2], [3]]),
        (1, None, [[1, 2, 3]]),
        (3, None, [[1], [2], [3]]),
        (None, 1, [[1], [2], [3]]),
        (None, 3, [[1, 2, 3]]),
    ],
)
def test_validate_X_reshapes_flat_input(n_samples, n_features, expected):
    """Use the target count or trained feature count to interpret a flat list."""
    result = validate_X([1, 2, 3], n_samples=n_samples, n_features=n_features)
    np.testing.assert_array_equal(result, expected)


def test_validate_X_preserves_original_input():
    """Reshaping a sample must leave the caller's array unchanged."""
    X = np.array([1.0, 2.0, 3.0])
    original = X.copy()

    result = validate_X(X, n_samples=1)

    assert result.shape == (1, 3)
    np.testing.assert_array_equal(X, original)


@pytest.mark.parametrize("X", [5, [[[1, 2]]]], ids=["scalar", "3d-array"])
def test_validate_X_rejects_invalid_dimensions(X):
    """Only vectors and matrices can describe features."""
    with pytest.raises(InvalidShapeError, match="1D or 2D"):
        validate_X(X)


@pytest.mark.parametrize("X", [[], [[]], np.empty((0, 3))])
def test_validate_X_rejects_empty_inputs(X):
    """Require at least one sample and one feature."""
    with pytest.raises(InvalidShapeError, match="empty"):
        validate_X(X)


@pytest.mark.parametrize(
    "X",
    [[1, "hello"], [[1, 2], [3]], [1, {}]],
    ids=["text", "ragged", "dictionary"],
)
def test_validate_X_rejects_invalid_inputs(X):
    """Explain why non-numeric values or uneven rows cannot form a matrix."""
    with pytest.raises(ValueError, match="convertible to a number"):
        validate_X(X)


def test_validate_X_rejects_sample_mismatch():
    """Each training row needs a corresponding target."""
    with pytest.raises(InvalidShapeError, match="samples"):
        validate_X([[1, 2], [3, 4], [5, 6]], n_samples=2)


def test_validate_X_rejects_feature_mismatch():
    """Reject prediction rows with more features than the model learned."""
    with pytest.raises(FeatureMismatchError, match="features"):
        validate_X([[1, 2, 3]], n_features=2)


def test_unnamed_prediction_uses_position():
    """Unnamed features follow training order and must still match its width."""
    assert get_feature_names([[1, 2]]) is None
    names = ("hours", "pages")

    result = validate_X([1, 2], n_features=2, feature_names=names)
    np.testing.assert_array_equal(result, [[1, 2]])

    with pytest.raises(FeatureMismatchError):
        validate_X([[1]], n_features=2, feature_names=names)


# Shared input rules


@pytest.mark.parametrize(
    "validate", [validate_X, validate_regression_y, validate_classification_y]
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_reject_non_finite_values(validate, value):
    """Reject NaN and both infinities in features, targets and labels."""
    with pytest.raises(ValueError, match="NaN|finite"):
        validate([1, value, 3])


@pytest.mark.parametrize("validate", [validate_regression_y, validate_classification_y])
@pytest.mark.parametrize(
    "y",
    [5, [[1, 2]], [[1, 2], [3, 4]], [[[1]]], [], np.empty((0, 1))],
    ids=["scalar", "row", "multiple-targets", "3d", "empty", "empty-column"],
)
def test_targets_require_one_value_per_sample(validate, y):
    """Reject empty targets, scalars, multiple target columns and 3D arrays."""
    with pytest.raises(InvalidShapeError):
        validate(y)


@pytest.mark.parametrize("validate", [validate_regression_y, validate_classification_y])
@pytest.mark.parametrize("count", [1, 3])
def test_targets_reject_sample_mismatch(validate, count):
    """Two targets cannot describe either one or three samples."""
    with pytest.raises(InvalidShapeError, match="target values"):
        validate([1, 2], n_samples=count)


@pytest.mark.parametrize("validate", [validate_regression_y, validate_classification_y])
def test_single_target_stays_a_vector(validate):
    """A single target column with one row must give shape (1,), not a scalar."""
    result = validate([[5]], n_samples=1)
    assert result.shape == (1,)
    assert result[0] == 5


@pytest.mark.parametrize(
    "validate, y, expected",
    [
        (validate_regression_y, np.array([[1.5], [2.5]]), [1.5, 2.5]),
        (validate_classification_y, np.array([["cat"], ["dog"]]), ["cat", "dog"]),
    ],
)
def test_target_columns_leave_original_input_unchanged(validate, y, expected):
    """Flatten one target column without changing the caller's array."""
    original = y.copy()
    result = validate(y, n_samples=2)

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(y, original)


# Regression targets and class labels


@pytest.mark.parametrize(
    "y, expected", [([-2, 0, 3], [-2, 0, 3]), (["1", "2"], [1, 2])]
)
def test_validate_regression_y_valid_inputs(y, expected):
    """Convert numbers and numeric strings into a vector of float64 targets."""
    result = validate_regression_y(y, n_samples=len(y))

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("y", [[1, "hello", 3], ["cat", "dog"]])
def test_validate_regression_y_rejects_invalid_values(y):
    """Regression requires a number for every target."""
    with pytest.raises(ValueError):
        validate_regression_y(y)


@pytest.mark.parametrize(
    "y",
    [
        [0, 1, 0],
        np.array([1, 2, 3]),
        [1.5, 2.5],
        ["cat", "dog", "cat"],
        [True, False],
        [1, 1],
        ["001", "002"],
    ],
)
def test_validate_classification_y_valid_inputs(y):
    """Preserve the values and type of each label, including leading zeros."""
    expected = np.array(y)
    result = validate_classification_y(y, n_samples=len(y))

    assert isinstance(result, np.ndarray)
    assert result.dtype.kind == expected.dtype.kind
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "y",
    [[1, "cat"], [True, 1], ["cat", None], [1, {}], [1 + 2j], [[1], [2, 3]]],
    ids=["mixed", "boolean-number", "missing", "dictionary", "complex", "ragged"],
)
def test_validate_classification_y_rejects_invalid_labels(y):
    """Reject mixed types, missing labels and unsupported values."""
    with pytest.raises(ValueError):
        validate_classification_y(y)


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_validate_classification_y_rejects_blank_labels(value):
    """Reject empty class names and names made entirely of whitespace."""
    with pytest.raises(ValueError, match="empty or whitespace"):
        validate_classification_y(["cat", value])


# Training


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
    """Use y to interpret three values as one sample or three samples."""
    features, targets = validate_X_y([1, 2, 3], y, task=task)

    assert features.shape == expected_shape
    assert targets.shape == (expected_shape[0],)
    np.testing.assert_array_equal(features.ravel(), [1, 2, 3])
    np.testing.assert_array_equal(targets, np.ravel(y))


def test_training_rejects_incompatible_lengths():
    """Reject training data when some samples lack a target."""
    with pytest.raises(InvalidShapeError, match="samples"):
        validate_X_y([1, 2, 3], [10, 20], task="regression")


def test_training_rejects_unknown_task():
    """An unknown task must not silently select a target validator."""
    with pytest.raises(ValueError, match="task"):
        validate_X_y([1], [2], task="unknown")


# Evaluation


def test_regression_targets_prevent_accidental_broadcasting():
    """Three predictions should produce three errors, not nine pairwise errors."""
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
    """A wrong prediction is still valid input if the label types agree."""
    left, right = validate_classification_targets(actual, predicted)

    np.testing.assert_array_equal(left, np.ravel(actual))
    np.testing.assert_array_equal(right, np.ravel(predicted))


@pytest.mark.parametrize(
    "actual, predicted", [(["1"], [1]), ([True], [1]), ([False], ["no"])]
)
def test_classification_metrics_reject_unlike_label_types(actual, predicted):
    """Keep numbers, booleans and text distinct when scoring predictions."""
    with pytest.raises(ValueError, match="same kind"):
        validate_classification_targets(actual, predicted)


@pytest.mark.parametrize(
    "validate", [validate_regression_targets, validate_classification_targets]
)
@pytest.mark.parametrize("actual, predicted", [([1, 2], [1]), ([1], [1, 2])])
def test_metrics_reject_incompatible_shapes(validate, actual, predicted):
    """Require exactly one prediction for every actual value."""
    with pytest.raises(InvalidShapeError):
        validate(actual, predicted)


@pytest.mark.parametrize(
    "validate", [validate_regression_targets, validate_classification_targets]
)
@pytest.mark.parametrize("actual, predicted", [([np.nan], [1]), ([1], [np.inf])])
def test_metrics_check_values_on_both_sides(validate, actual, predicted):
    """Check actual values and predictions for invalid numbers."""
    with pytest.raises(ValueError):
        validate(actual, predicted)


# Optional pandas support


@pytest.fixture
def pd():
    """Skip only the pandas tests when pandas is unavailable."""
    return pytest.importorskip("pandas")


def test_dataframe_and_series_keep_their_original_order(pd):
    """Keep matching rows together even when their labels are out of order."""
    X = pd.DataFrame({"hours": [3, 2], "pages": [5, 6]}, index=["B", "A"])
    y = pd.Series([8, 9], index=["B", "A"])
    before_X, before_y = X.copy(), y.copy()

    features, targets = validate_X_y(X, y, task="regression")

    np.testing.assert_array_equal(features, [[3, 5], [2, 6]])
    np.testing.assert_array_equal(targets, [8, 9])
    pd.testing.assert_frame_equal(X, before_X)
    pd.testing.assert_series_equal(y, before_y)


def test_series_and_single_column_dataframe(pd):
    """Accept a Series as one feature and keep class codes such as '01' intact."""
    X = pd.Series([1, 2], index=["a", "b"])
    y = pd.DataFrame({"class": ["01", "02"]}, index=X.index, dtype="string")

    features, labels = validate_X_y(X, y, task="classification")

    np.testing.assert_array_equal(features, [[1], [2]])
    np.testing.assert_array_equal(labels, ["01", "02"])


def test_pandas_training_rejects_shuffled_indexes(pd):
    """Catch labels assigned to the wrong training rows before conversion."""
    X = pd.DataFrame({"hours": [1, 2]}, index=["a", "b"])
    y = pd.Series([1, 2], index=["b", "a"])

    with pytest.raises(InvalidShapeError, match="row labels"):
        validate_X_y(X, y, task="regression")


@pytest.mark.parametrize(
    "validate", [validate_regression_targets, validate_classification_targets]
)
def test_pandas_metrics_reject_shuffled_indexes(pd, validate):
    """Do not score predictions against a different row order."""
    with pytest.raises(InvalidShapeError, match="row labels"):
        validate(pd.Series([1, 2], index=[1, 2]), pd.Series([2, 1], index=[2, 1]))


def test_pandas_feature_names(pd):
    """Keep training column names in order and reject duplicate names."""
    frame = pd.DataFrame({"hours": [1], "pages": [2]})
    names = get_feature_names(frame)
    assert names == ("hours", "pages")
    np.testing.assert_array_equal(validate_X(frame, feature_names=names), [[1, 2]])

    frame.columns = ["hours", "hours"]
    with pytest.raises(FeatureMismatchError, match="unique"):
        validate_X(frame)


@pytest.mark.parametrize("columns", [["b", "a"], ["a", "c"], ["a"]])
def test_pandas_prediction_checks_column_names_and_order(pd, columns):
    """Catch reordered, renamed or missing columns before prediction."""
    predict = pd.DataFrame([[1] * len(columns)], columns=columns)

    with pytest.raises(FeatureMismatchError, match="training order"):
        validate_X(predict, feature_names=("a", "b"))


@pytest.mark.parametrize(
    "validate", [validate_X, validate_regression_y, validate_classification_y]
)
def test_pandas_missing_values_are_rejected(pd, validate):
    """Reject a missing value in a pandas integer column."""
    with pytest.raises(ValueError):
        validate(pd.Series([1, pd.NA], dtype="Int64"))


def test_pandas_and_list_use_positional_order(pd):
    """Pair rows by position when only one input has a pandas index."""
    features, targets = validate_X_y(
        pd.DataFrame({"x": [3, 2]}, index=[5, 7]), [6, 4], task="regression"
    )

    np.testing.assert_array_equal(features, [[3], [2]])
    np.testing.assert_array_equal(targets, [6, 4])
