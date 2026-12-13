"""Shared input checks for Mylo models and metrics."""

import numpy as np

from mylo.exceptions import FeatureMismatchError, InvalidShapeError


def _as_numbers(values, message):
    """Convert real-valued data without silently dropping an imaginary part."""
    try:
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("Complex numbers are unsupported.")
        return np.asarray(array, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError(message) from e


def _check_indexes(left, right, names):
    """Compare pandas indexes before conversion removes the row labels."""
    left_index = getattr(left, "index", None)
    right_index = getattr(right, "index", None)

    # Python lists also have an index method. Only pandas-like indexes have equals.
    if hasattr(left_index, "equals") and hasattr(right_index, "equals"):
        if not left_index.equals(right_index):
            raise InvalidShapeError(
                f"{names} must have the same row labels in the same order. "
                "Align the rows before passing them to Mylo."
            )


def get_feature_names(X):
    """Return DataFrame column names in order, or None for unnamed input."""
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    if not columns.is_unique:
        raise FeatureMismatchError("Each feature column must have a unique name.")
    return tuple(columns)


def validate_X(X, *, n_samples=None, n_features=None, feature_names=None):
    """
    Validate numerical features and return a two-dimensional matrix.

    Parameters
    ----------
    X : array-like of shape (n_samples,) or (n_samples, n_features)
        Each row represents a sample. Each column represents a feature.
    n_samples : int, optional
        Expected number of samples, usually obtained from the targets.
    n_features : int, optional
        Expected number of features learned during training.
    feature_names : sequence, optional
        Training column names in order. Unnamed inputs are checked by position.

    Returns
    -------
    ndarray of shape (n_samples, n_features)
        Validated features with dtype float64.

    Raises
    ------
    InvalidShapeError
        If the dimensions or sample count are invalid.
    FeatureMismatchError
        If feature counts or named columns are incompatible.
    ValueError
        If the values cannot be converted to finite real numbers.

    Notes
    -----
    A flat input defaults to one feature per sample. A single target or
    a known multi-feature model can identify it as one sample instead.
    An explicit matrix keeps its original orientation.
    """
    columns = get_feature_names(X)

    if feature_names is not None:
        expected = tuple(feature_names)

        if n_features is None:
            n_features = len(expected)

        if n_features != len(expected):
            raise FeatureMismatchError(
                "n_features must match the training column count."
            )

        if columns is not None and columns != expected:
            raise FeatureMismatchError(
                f"Expected columns {expected} in training order, but received {columns}."
            )

    X = _as_numbers(
        X,
        "Every value must be numerical or convertible to a number, "
        "and every sample must contain the same number of features.",
    )

    if X.ndim not in (1, 2):
        raise InvalidShapeError(
            f"Expected a 1D or 2D array. Received a {X.ndim}D array of shape {X.shape}."
        )

    if X.size == 0:
        raise InvalidShapeError(
            "Expected at least one sample and one feature. "
            f"Received an empty array of shape {X.shape}."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "X must contain only finite values. Check for NaN or infinity."
        )

    if X.ndim == 1:
        if n_samples == 1 or (
            n_samples is None and n_features is not None and n_features > 1
        ):
            X = X.reshape(1, -1)
        else:
            X = X.reshape(-1, 1)

    if n_samples is not None and X.shape[0] != n_samples:
        raise InvalidShapeError(
            f"Expected {n_samples} samples, but received {X.shape[0]}."
        )

    if n_features is not None and X.shape[1] != n_features:
        raise FeatureMismatchError(
            f"Expected {n_features} features, but received {X.shape[1]}."
        )

    return X


def _target_vector(y, n_samples):
    """Require a non-empty vector with exactly one target per sample."""
    if y.size == 0:
        raise InvalidShapeError("y must contain at least one target value.")

    # Flattening multiple target columns would create extra samples.
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)

    if y.ndim != 1:
        raise InvalidShapeError(
            "Expected one target per sample with shape (n_samples,) "
            f"or (n_samples, 1). Received shape {y.shape}."
        )

    if n_samples is not None and y.size != n_samples:
        raise InvalidShapeError(
            f"Expected {n_samples} target values, but received {y.size}."
        )

    return y


def validate_regression_y(y, *, n_samples=None):
    """
    Validate one finite numerical target per regression sample.

    Parameters
    ----------
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Target values. A single column is converted to a 1D array.
    n_samples : int, optional
        Expected number of samples in X.

    Returns
    -------
    ndarray of shape (n_samples,)
        Validated target values with dtype float64.

    Raises
    ------
    InvalidShapeError
        If y is empty, has an invalid shape, or has the wrong target count.
    ValueError
        If y cannot be converted to finite real numbers.
    """
    y = _as_numbers(
        y, "Each regression target must be a real number or convertible to one."
    )

    y = _target_vector(y, n_samples)

    if not np.isfinite(y).all():
        raise ValueError("Regression targets cannot contain NaN or infinity.")

    return y


def validate_classification_y(y, *, n_samples=None):
    """
    Validate one class label per sample without encoding the classes.

    Parameters
    ----------
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Labels from one family of values: strings, real numbers, or booleans.
    n_samples : int, optional
        Expected number of samples in X.

    Returns
    -------
    ndarray of shape (n_samples,)
        Labels in their original order. Numeric-looking strings stay strings.

    Raises
    ------
    InvalidShapeError
        If y is empty, has an invalid shape, or has the wrong target count.
    ValueError
        If labels are blank, missing, non-finite, mixed, or unsupported.
    """
    # Preserve mixed Python types until we can check them. Otherwise NumPy
    # could quietly turn [1, "cat"] into ["1", "cat"].
    y = _target_vector(np.asarray(y, dtype=object), n_samples)

    if all(isinstance(label, str) for label in y):
        if any(not label.strip() for label in y):
            raise ValueError("Class labels cannot be empty or whitespace only.")

        return np.asarray(y, dtype=str)

    if all(isinstance(label, (bool, np.bool_)) for label in y):
        return np.asarray(y, dtype=bool)

    for label in y:
        if isinstance(label, (bool, np.bool_)) or not isinstance(
            label, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                "Use one kind of class label throughout: numbers, strings, or "
                "booleans. Check for mixed types or missing labels."
            )

        if isinstance(label, (float, np.floating)) and not np.isfinite(label):
            raise ValueError("Class labels cannot contain NaN or infinity.")

    # A shared floating-point dtype can round large integer labels.
    original = y.tolist()
    labels = np.asarray(original)

    if labels.tolist() != original:
        return y

    return labels


def validate_X_y(X, y, *, task):
    """
    Validate paired training inputs and return the feature matrix and targets.

    Set task to 'regression' or 'classification'. When both inputs have
    pandas indexes, their labels and order must match before conversion.
    """
    _check_indexes(X, y, "X and y")

    if task == "regression":
        targets = validate_regression_y(y)
    elif task == "classification":
        targets = validate_classification_y(y)
    else:
        raise ValueError("task must be 'regression' or 'classification'.")

    # The target count resolves the orientation of a flat feature array.
    features = validate_X(X, n_samples=targets.size)

    return features, targets


def validate_regression_targets(y_true, y_pred):
    """Return two aligned 1D float arrays for a regression metric."""
    _check_indexes(y_true, y_pred, "y_true and y_pred")

    actual = validate_regression_y(y_true)
    predicted = validate_regression_y(y_pred, n_samples=actual.size)

    return actual, predicted


def _label_kind(labels):
    """Classify a validated vector by the kind of label it contains."""
    if np.issubdtype(labels.dtype, np.str_):
        return "string"

    if np.issubdtype(labels.dtype, np.bool_):
        return "boolean"

    return "number"


def validate_classification_targets(y_true, y_pred):
    """Return aligned 1D labels of the same kind for a classification metric."""
    _check_indexes(y_true, y_pred, "y_true and y_pred")

    actual = validate_classification_y(y_true)
    predicted = validate_classification_y(y_pred, n_samples=actual.size)

    if _label_kind(actual) != _label_kind(predicted):
        raise ValueError("y_true and y_pred must use the same kind of class labels.")

    return actual, predicted
