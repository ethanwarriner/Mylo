"""Check data before training, prediction and scoring.

Training starts with validate_X_y. Prediction uses validate_X with the
feature count and column names saved during training. Metrics use
validate_regression_targets or validate_classification_targets.

Each row of X describes one sample. Its target is the value at the
same position in y. Check pandas labels before NumPy removes them.
"""

import numpy as np

from mylo.exceptions import FeatureMismatchError, InvalidShapeError


def _as_numbers(values, message):
    """Convert input data to float64 or raise ValueError with the supplied message."""
    try:
        return np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError(message) from e


def _check_indexes(left, right, names):
    """If both inputs have pandas indexes, require identical row labels in order."""
    left_index = getattr(left, "index", None)
    right_index = getattr(right, "index", None)

    # Lists also have an index method. Only compare indexes that support equals.
    if hasattr(left_index, "equals") and hasattr(right_index, "equals"):
        if not left_index.equals(right_index):
            raise InvalidShapeError(
                f"{names} must have the same row labels in the same order. "
                "Align the rows before passing them to Mylo."
            )


def get_feature_names(X):
    """Return unique column names in order, or None for inputs without columns."""
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    if not columns.is_unique:
        raise FeatureMismatchError("Each feature column must have a unique name.")
    return tuple(columns)


def validate_X(X, *, n_samples=None, n_features=None, feature_names=None):
    """Return a finite float64 matrix with samples in rows and features in columns.

    A flat list like [2, 5, 8] usually means three samples with one feature.
    Read it as one row if there is one training target or the model expects
    several features at prediction time. Keep explicit matrices as supplied.

    Use n_samples to check the row count and n_features to check the column
    count. Check named columns against feature_names in training order.
    """
    columns = get_feature_names(X)

    if feature_names is not None and columns is not None:
        if columns != tuple(feature_names):
            raise FeatureMismatchError(
                f"Expected columns {feature_names} in training order, "
                f"but received {columns}."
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
        if n_samples == 1:
            X = X.reshape(1, -1)
        elif n_samples is None and n_features is not None and n_features > 1:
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
    """Return a nonempty 1D vector with exactly one target per sample."""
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
    """Return one finite float64 target per sample in a 1D array."""
    y = _as_numbers(
        y, "Each regression target must be a real number or convertible to one."
    )

    y = _target_vector(y, n_samples)

    if not np.isfinite(y).all():
        raise ValueError("Regression targets cannot contain NaN or infinity.")

    return y


def validate_classification_y(y, *, n_samples=None):
    """Return one label per sample, keeping strings, booleans and numbers separate.

    Keep numeric-looking strings such as "001" intact. Reject blank labels,
    missing values and mixtures such as [True, 1].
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

    # Python counts True and False as integers. Reject them in numeric labels.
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

    # Mixing integers and floats can round two distinct class labels into one.
    original = y.tolist()
    labels = np.asarray(original)

    if labels.tolist() != original:
        return y

    return labels


def validate_X_y(X, y, *, task):
    """Pair each training row with a target for regression or classification.

    Check y first so its length tells us how many rows a flat X represents.
    """
    _check_indexes(X, y, "X and y")

    if task == "regression":
        targets = validate_regression_y(y)
    elif task == "classification":
        targets = validate_classification_y(y)
    else:
        raise ValueError("task must be 'regression' or 'classification'.")

    features = validate_X(X, n_samples=targets.size)

    return features, targets


def validate_regression_targets(y_true, y_pred):
    """Return equal-length vectors so each error compares just one pair of values."""
    _check_indexes(y_true, y_pred, "y_true and y_pred")

    actual = validate_regression_y(y_true)
    predicted = validate_regression_y(y_pred, n_samples=actual.size)

    return actual, predicted


def _label_kind(labels):
    """Treat integers and floats as numbers, distinct from strings and booleans."""
    if np.issubdtype(labels.dtype, np.str_):
        return "string"

    if np.issubdtype(labels.dtype, np.bool_):
        return "boolean"

    return "number"


def validate_classification_targets(y_true, y_pred):
    """Pair labels of the same kind even if the predicted classes differ."""
    _check_indexes(y_true, y_pred, "y_true and y_pred")

    actual = validate_classification_y(y_true)
    predicted = validate_classification_y(y_pred, n_samples=actual.size)

    if _label_kind(actual) != _label_kind(predicted):
        raise ValueError("y_true and y_pred must use the same kind of class labels.")

    return actual, predicted
