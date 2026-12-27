"""Evaluation metrics for single-label binary and multiclass classification."""

import warnings

import numpy as np

from mylo._validation import (
    _label_kind,
    validate_classification_targets,
    validate_classification_y,
)
from mylo.exceptions import (
    InvalidParameterError,
    InvalidShapeError,
    UndefinedMetricWarning,
)


def accuracy_score(y_true, y_pred):
    r"""
    Return the fraction of samples classified correctly.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Actual and predicted labels in the same sample order.

    Returns
    -------
    float
        Accuracy from 0 to 1. A high score can hide mistakes on rare classes.

    Notes
    -----
    .. math::

        \mathrm{Accuracy} = \frac{\text{correct predictions}}{\text{total samples}}

    Examples
    --------
    Four of the five predictions are correct.

    >>> from mylo.metrics import accuracy_score
    >>> accuracy_score([1, 0, 1, 1, 0], [1, 0, 0, 1, 0])
    0.8
    """
    actual, predicted = validate_classification_targets(y_true, y_pred)

    # Preserve integer identities when comparing different numeric dtypes.
    if actual.dtype != predicted.dtype:
        actual = actual.astype(object)
        predicted = predicted.astype(object)

    return float(np.mean(actual == predicted))


def confusion_matrix(y_true, y_pred, *, labels=None):
    r"""
    Count predictions by actual class (rows) and predicted class (columns).

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Actual and predicted labels in the same sample order.
    labels : array-like of shape (n_classes,), optional
        Row and column order. By default, Mylo sorts all observed labels.
        A custom order must include each observed class exactly once.
        Extra classes get a row and column of zeros.

    Returns
    -------
    ndarray of shape (n_classes, n_classes)
        Integer counts. Correct predictions appear on the main diagonal.

    Notes
    -----
    With the negative class first, the binary matrix contains true
    negatives, false positives, false negatives and true positives.

    .. math::

        C = \begin{bmatrix} TN & FP \\ FN & TP \end{bmatrix}

    Examples
    --------
    The second row shows that one actual 1 was predicted as 0.

    >>> from mylo.metrics import confusion_matrix
    >>> confusion_matrix([1, 0, 1, 1, 0], [1, 0, 0, 1, 0], labels=[0, 1])
    array([[2, 0],
           [1, 2]])
    """
    class_labels, actual, predicted = _encode_targets(y_true, y_pred, labels=labels)
    n_classes = len(class_labels)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)

    # Count every occurrence, including repeated (actual, predicted) pairs.
    np.add.at(matrix, (actual, predicted), 1)
    return matrix


def precision_score(y_true, y_pred, *, positive_label=None):
    r"""
    Of the predictions for a class, what fraction were correct?

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Actual and predicted labels in the same sample order.
    positive_label : scalar, optional
        Select one class by its label. It must appear in either input.

    Returns
    -------
    float or ndarray of shape (n_classes,)
        The precision for the selected class, or one score per class in sorted order.

    Warns
    -----
    UndefinedMetricWarning
        If no samples are predicted as a class, its precision is
        undefined and Mylo returns NaN for that class.

    Notes
    -----
    .. math::

        \mathrm{Precision} = \frac{TP}{TP + FP}

    The denominator counts true positives (TP) and false positives (FP).

    Examples
    --------
    Both predictions of class 1 were correct.

    >>> from mylo.metrics import precision_score
    >>> actual = [1, 0, 1, 1, 0]
    >>> predicted = [1, 0, 0, 1, 0]
    >>> precision_score(actual, predicted, positive_label=1)
    1.0
    """
    class_labels, correct, _, predicted_counts = _prepare_classification_counts(
        y_true, y_pred
    )

    return _divide_scores(
        numerator=correct,
        denominator=predicted_counts,
        class_labels=class_labels,
        positive_label=positive_label,
        metric_name="Precision",
        reason="no samples were predicted as this class",
    )


def recall_score(y_true, y_pred, *, positive_label=None):
    r"""
    Of the samples belonging to a class, what fraction did the model find?

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Actual and predicted labels in the same sample order.
    positive_label : scalar, optional
        Select one class by its label. It must appear in either input.

    Returns
    -------
    float or ndarray of shape (n_classes,)
        The recall for the selected class, or one score per class in sorted order.

    Warns
    -----
    UndefinedMetricWarning
        If a class has no actual samples, its recall is
        undefined and Mylo returns NaN for that class.

    Notes
    -----
    .. math::

        \mathrm{Recall} = \frac{TP}{TP + FN}

    The denominator counts true positives (TP) and false negatives (FN).

    Examples
    --------
    The model found two of the three samples in class 1.

    >>> from mylo.metrics import recall_score
    >>> actual = [1, 0, 1, 1, 0]
    >>> predicted = [1, 0, 0, 1, 0]
    >>> round(recall_score(actual, predicted, positive_label=1), 4)
    0.6667
    """
    class_labels, correct, actual_counts, _ = _prepare_classification_counts(
        y_true, y_pred
    )

    return _divide_scores(
        numerator=correct,
        denominator=actual_counts,
        class_labels=class_labels,
        positive_label=positive_label,
        metric_name="Recall",
        reason="no actual samples belong to this class",
    )


def f1_score(y_true, y_pred, *, positive_label=None):
    r"""
    Measure the balance between precision and recall using their harmonic mean.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Actual and predicted labels in the same sample order.
    positive_label : scalar, optional
        Select one class by its label. It must appear in either input.

    Returns
    -------
    float or ndarray of shape (n_classes,)
        F1 for the selected class, or one score per class in sorted order.

    Notes
    -----
    .. math::

        F_1 = \frac{2TP}{2TP + FP + FN}

    The score is zero if the class appears in only one of the two inputs.

    Examples
    --------
    Class 1 has two true positives, no false positives and one false negative.

    >>> from mylo.metrics import f1_score
    >>> actual = [1, 0, 1, 1, 0]
    >>> predicted = [1, 0, 0, 1, 0]
    >>> f1_score(actual, predicted, positive_label=1)
    0.8
    """
    class_labels, correct, actual_counts, predicted_counts = (
        _prepare_classification_counts(y_true, y_pred)
    )

    return _divide_scores(
        numerator=2 * correct,
        denominator=actual_counts + predicted_counts,
        class_labels=class_labels,
        positive_label=positive_label,
        metric_name="F1 score",
        reason="no actual or predicted samples belong to this class",
    )


def _validate_label_values(values, reference, parameter):
    """Check that the supplied labels match the type of the target labels."""
    try:
        values = np.asarray(values, dtype=object)
        if values.ndim != 1 or values.size == 0:
            raise InvalidParameterError(
                f"{parameter} must be a non-empty, one-dimensional sequence."
            )
        validated = validate_classification_y(values)
    except (TypeError, ValueError, OverflowError, InvalidShapeError) as error:
        raise InvalidParameterError(f"Invalid {parameter}: {error}") from error

    if _label_kind(validated) != _label_kind(reference):
        raise InvalidParameterError(
            f"{parameter} must use the same kind of class labels as y_true and y_pred."
        )

    return validated


def _encode_targets(y_true, y_pred, *, labels=None):
    """Give each class a position and replace its labels with that position."""
    actual, predicted = validate_classification_targets(y_true, y_pred)

    # Python numbers keep large integer labels distinct from nearby floats.
    actual_values = actual.tolist()
    predicted_values = predicted.tolist()
    observed = set(actual_values).union(predicted_values)

    if labels is None:
        class_labels = validate_classification_y(sorted(observed))
    else:
        class_labels = _validate_label_values(labels, actual, "labels")

    indices = {label: i for i, label in enumerate(class_labels.tolist())}

    if labels is not None:
        if len(indices) != len(class_labels):
            raise InvalidParameterError("labels must contain unique class labels.")

        missing = observed.difference(indices)
        if missing:
            raise InvalidParameterError(
                "labels must include every actual and predicted class. "
                f"Missing classes: {sorted(missing)!r}."
            )

    actual_indices = np.array([indices[v] for v in actual_values], dtype=np.intp)
    predicted_indices = np.array([indices[v] for v in predicted_values], dtype=np.intp)

    return class_labels, actual_indices, predicted_indices


def _prepare_classification_counts(y_true, y_pred):
    """Count correct predictions, actual samples and predictions per class."""
    labels, actual, predicted = _encode_targets(y_true, y_pred)
    n_classes = len(labels)

    correct = np.bincount(actual[actual == predicted], minlength=n_classes)
    actual_counts = np.bincount(actual, minlength=n_classes)
    predicted_counts = np.bincount(predicted, minlength=n_classes)

    return labels, correct, actual_counts, predicted_counts


def _positive_index(class_labels, positive_label):
    """Find the position of a requested class by its label."""
    if not np.isscalar(positive_label):
        raise InvalidParameterError("positive_label must be a single class label.")

    label = _validate_label_values(
        [positive_label], class_labels, "positive_label"
    ).item()

    try:
        return class_labels.tolist().index(label)
    except ValueError as error:
        raise InvalidParameterError(
            f"positive_label {label!r} does not appear in y_true or y_pred."
        ) from error


def _divide_scores(
    numerator,
    denominator,
    *,
    class_labels,
    positive_label,
    metric_name,
    reason,
):
    """Return per-class scores and warn only for requested undefined scores."""
    if positive_label is not None:
        selected = [_positive_index(class_labels, positive_label)]
        numerator = numerator[selected]
        denominator = denominator[selected]
        class_labels = class_labels[selected]

    valid = denominator != 0
    scores = np.full(denominator.shape, np.nan)
    np.divide(numerator, denominator, out=scores, where=valid)

    for label in class_labels[~valid].tolist():
        warnings.warn(
            f"{metric_name} is undefined for class {label!r} because {reason}. "
            "Returning NaN.",
            UndefinedMetricWarning,
            stacklevel=3,
        )

    return scores.item() if positive_label is not None else scores
