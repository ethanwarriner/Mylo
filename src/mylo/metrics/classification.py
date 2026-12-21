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
    Calculate the proportion of correctly classified samples.

    Supports binary and multiclass classification using numerical,
    string or boolean class labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual class labels.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted class labels in the same sample order.

    Returns
    -------
    float
        Proportion of correctly classified samples between 0 and 1.
        The best possible value is 1.0.

    Raises
    ------
    InvalidShapeError
        If either input is empty, has an invalid shape, or the sample
        counts or pandas indexes do not match.

    ValueError
        If class labels are missing, non-finite, unsupported or
        contain incompatible label types.

    Notes
    -----
    Accuracy is defined as

    .. math::

        \mathrm{Accuracy} =
        \frac{1}{n}\sum_{i=1}^{n}
        \mathbb{1}(y_i = \hat{y}_i)

    where :math:`n` is the number of samples, :math:`y_i` is the
    actual class label and :math:`\hat{y}_i` is the predicted class
    label.

    The indicator function :math:`\mathbb{1}` returns 1 when the
    prediction is correct and 0 otherwise.

    Accuracy can be misleading when classes are imbalanced. Consider
    examining precision, recall and F1 score alongside accuracy.

    Examples
    --------
    Calculate binary classification accuracy.

    >>> from mylo.metrics import accuracy_score
    >>> y_true = [1, 0, 1, 1, 0]
    >>> y_pred = [1, 0, 0, 1, 0]
    >>> accuracy_score(y_true, y_pred)
    0.8

    Calculate multiclass classification accuracy.

    >>> y_true = [0, 1, 2, 1, 2]
    >>> y_pred = [0, 2, 2, 1, 0]
    >>> accuracy_score(y_true, y_pred)
    0.6

    Calculate accuracy using string class labels.

    >>> y_true = ["Cat", "Dog", "Cat", "Bird", "Dog"]
    >>> y_pred = ["Cat", "Dog", "Dog", "Bird", "Cat"]
    >>> accuracy_score(y_true, y_pred)
    0.6
    """
    actual, predicted = validate_classification_targets(y_true, y_pred)

    # Preserve integer identities when comparing different numeric dtypes.
    if actual.dtype != predicted.dtype:
        actual = actual.astype(object)
        predicted = predicted.astype(object)

    return float(np.mean(actual == predicted))


def confusion_matrix(y_true, y_pred, *, labels=None):
    r"""
    Compute a confusion matrix to evaluate classification performance.

    Each row represents an actual class and each column represents
    a predicted class. Each element contains the number of samples
    corresponding to that combination of actual and predicted labels.

    Supports binary and multiclass classification using numerical,
    string or boolean class labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual class labels.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted class labels in the same sample order.

    labels : array-like of shape (n_classes,), default=None
        Class labels specifying the order of rows and columns.

        If None, the sorted unique labels appearing in either
        ``y_true`` or ``y_pred`` are used.

        Explicitly provided labels must be unique and include every
        observed class. Additional unobserved classes are permitted
        and produce rows and columns containing zeros.

    Returns
    -------
    matrix : ndarray of shape (n_classes, n_classes)
        Integer matrix containing the number of samples belonging
        to each combination of actual and predicted classes.

    Raises
    ------
    InvalidShapeError
        If either target input is empty, has an invalid shape, or
        the sample counts or pandas indexes do not match.

    InvalidParameterError
        If labels is empty, contains duplicates, excludes observed
        classes, has an invalid shape or contains incompatible
        class labels.

    ValueError
        If target labels are missing, non-finite, unsupported or
        contain incompatible label types.

    Notes
    -----
    Each element of the confusion matrix is defined as

    .. math::

        C_{ij} =
        \sum_{k=1}^{n}
        \mathbb{1}(y_k = c_i \land \hat{y}_k = c_j)

    where :math:`n` is the number of samples, :math:`c_i` is the
    actual class and :math:`c_j` is the predicted class.

    Correct predictions appear along the main diagonal. Incorrect
    predictions appear outside the main diagonal.

    For binary classification with the negative class first and
    the positive class second, the confusion matrix takes the form

    .. math::

        C =
        \begin{bmatrix}
            TN & FP \\
            FN & TP
        \end{bmatrix}

    - **True Negative (TN)**: A negative sample correctly predicted
      as negative.
    - **False Positive (FP)**: A negative sample incorrectly predicted
      as positive.
    - **False Negative (FN)**: A positive sample incorrectly predicted
      as negative.
    - **True Positive (TP)**: A positive sample correctly predicted
      as positive.

    For multiclass classification, each class can be evaluated
    individually by treating that class as positive and all
    remaining classes as negative.

    The sum of all elements equals the total number of samples.

    Examples
    --------
    Construct a binary confusion matrix.

    >>> from mylo.metrics import confusion_matrix
    >>> y_true = [1, 0, 1, 1, 0]
    >>> y_pred = [1, 0, 0, 1, 0]
    >>> confusion_matrix(y_true, y_pred)
    array([[2, 0],
           [1, 2]])

    Construct a multiclass confusion matrix.

    >>> y_true = [0, 1, 2, 1, 2]
    >>> y_pred = [0, 2, 2, 1, 0]
    >>> confusion_matrix(y_true, y_pred)
    array([[1, 0, 0],
           [0, 1, 1],
           [1, 0, 1]])

    Specify a custom class ordering.

    >>> confusion_matrix(y_true, y_pred, labels=[2, 0, 1])
    array([[1, 1, 0],
           [0, 1, 0],
           [1, 0, 1]])

    Construct a confusion matrix using string class labels.

    >>> y_true = ["Cat", "Dog", "Cat", "Bird", "Dog"]
    >>> y_pred = ["Cat", "Dog", "Dog", "Bird", "Cat"]
    >>> confusion_matrix(y_true, y_pred)
    array([[1, 0, 0],
           [0, 1, 1],
           [0, 1, 1]])

    Include a class that does not appear in either target input.

    >>> confusion_matrix([0, 1, 1], [0, 0, 1], labels=[0, 1, 2])
    array([[1, 0, 0],
           [1, 1, 0],
           [0, 0, 0]])
    """
    class_labels, actual, predicted = _encode_targets(y_true, y_pred, labels=labels)
    n_classes = len(class_labels)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)

    # Count every occurrence, including repeated (actual, predicted) pairs.
    np.add.at(matrix, (actual, predicted), 1)
    return matrix


def precision_score(y_true, y_pred, *, positive_label=None):
    r"""
    Calculate the proportion of positive predictions that are correct.

    Precision measures how reliably a model identifies a particular
    class. It is especially useful when false positives are costly.

    Supports binary and multiclass classification using numerical,
    string or boolean class labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual class labels.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted class labels in the same sample order.

    positive_label : scalar or None, default=None
        Class label to treat as positive.

        If None, precision is calculated independently for every
        observed class.

        If provided, only the precision of the specified class is
        returned. The label must appear in either ``y_true`` or
        ``y_pred``.

    Returns
    -------
    precision : float or ndarray of shape (n_classes,)
        Precision score between 0 and 1 for each requested class.

        If ``positive_label`` is None, an array of precision scores
        is returned in sorted class order. Otherwise, a single float
        is returned.

        Undefined precision scores are returned as NaN.

    Raises
    ------
    InvalidShapeError
        If either target input is empty, has an invalid shape, or
        the sample counts or pandas indexes do not match.

    InvalidParameterError
        If positive_label is invalid, incompatible with the target
        labels or absent from both target inputs.

    ValueError
        If target labels are missing, non-finite, unsupported or
        contain incompatible label types.

    Warns
    -----
    UndefinedMetricWarning
        If no samples were predicted as a requested class, making
        its precision undefined.

    See Also
    --------
    recall_score : Calculate the proportion of actual positives identified.
    f1_score : Calculate the harmonic mean of precision and recall.
    confusion_matrix : Count actual and predicted class combinations.

    Notes
    -----
    Precision is defined as

    .. math::

        \mathrm{Precision} = \frac{TP}{TP + FP}

    where:

    - :math:`TP` is the number of true positives.
    - :math:`FP` is the number of false positives.
    - :math:`TP + FP` is the total number of predicted positives.

    For multiclass classification, each class is evaluated
    independently by treating that class as positive and all
    remaining classes as negative.

    A precision of 1 means every prediction of the requested class
    was correct. High precision alone does not guarantee that all
    actual samples belonging to that class were identified.

    Precision is undefined when

    .. math::

        TP + FP = 0

    In this situation, Mylo returns NaN and issues an
    ``UndefinedMetricWarning`` for the affected requested class.

    Examples
    --------
    Calculate precision for every class in a binary classification
    problem.

    >>> from mylo.metrics import precision_score
    >>> y_true = [1, 0, 1, 1, 0]
    >>> y_pred = [1, 0, 0, 1, 0]
    >>> precision_score(y_true, y_pred).round(4)
    array([0.6667, 1.    ])

    Calculate precision for a specific positive class.

    >>> precision_score(y_true, y_pred, positive_label=1)
    1.0
    >>> round(precision_score(y_true, y_pred, positive_label=0), 4)
    0.6667

    Calculate precision for a multiclass classification problem.

    >>> y_true = [0, 1, 2, 1, 2]
    >>> y_pred = [0, 2, 2, 1, 0]
    >>> precision_score(y_true, y_pred)
    array([0.5, 1. , 0.5])

    Calculate precision using string class labels.

    >>> y_true = ["Cat", "Dog", "Cat", "Bird", "Dog"]
    >>> y_pred = ["Cat", "Dog", "Dog", "Bird", "Cat"]
    >>> precision_score(y_true, y_pred)
    array([1. , 0.5, 0.5])
    >>> precision_score(y_true, y_pred, positive_label="Dog")
    0.5
    """
    class_labels, counts = _prepare_classification_counts(y_true, y_pred)
    true_positives = counts[:, 0]
    false_positives = counts[:, 1]

    return _divide_scores(
        numerator=true_positives,
        denominator=true_positives + false_positives,
        class_labels=class_labels,
        positive_label=positive_label,
        metric_name="Precision",
        reason="no samples were predicted as this class",
    )


def recall_score(y_true, y_pred, *, positive_label=None):
    r"""
    Calculate the proportion of actual positives correctly identified.

    Recall measures how effectively a model identifies samples
    belonging to a particular class. It is especially useful when
    false negatives are costly.

    Supports binary and multiclass classification using numerical,
    string or boolean class labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual class labels.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted class labels in the same sample order.

    positive_label : scalar or None, default=None
        Class label to treat as positive.

        If None, recall is calculated independently for every
        observed class.

        If provided, only the recall of the specified class is
        returned. The label must appear in either ``y_true`` or
        ``y_pred``.

    Returns
    -------
    recall : float or ndarray of shape (n_classes,)
        Recall score between 0 and 1 for each requested class.

        If ``positive_label`` is None, an array of recall scores
        is returned in sorted class order. Otherwise, a single float
        is returned.

        Undefined recall scores are returned as NaN.

    Raises
    ------
    InvalidShapeError
        If either target input is empty, has an invalid shape, or
        the sample counts or pandas indexes do not match.

    InvalidParameterError
        If positive_label is invalid, incompatible with the target
        labels or absent from both target inputs.

    ValueError
        If target labels are missing, non-finite, unsupported or
        contain incompatible label types.

    Warns
    -----
    UndefinedMetricWarning
        If no actual samples belong to a requested class, making
        its recall undefined.

    See Also
    --------
    precision_score : Calculate the proportion of correct positive predictions.
    f1_score : Calculate the harmonic mean of precision and recall.
    confusion_matrix : Count actual and predicted class combinations.

    Notes
    -----
    Recall is defined as

    .. math::

        \mathrm{Recall} = \frac{TP}{TP + FN}

    where:

    - :math:`TP` is the number of true positives.
    - :math:`FN` is the number of false negatives.
    - :math:`TP + FN` is the total number of actual positives.

    For multiclass classification, each class is evaluated
    independently by treating that class as positive and all
    remaining classes as negative.

    A recall of 1 means every actual sample belonging to the
    requested class was correctly identified. High recall alone
    does not guarantee that every positive prediction was correct.

    Recall is also known as sensitivity or the true positive rate.

    Recall is undefined when

    .. math::

        TP + FN = 0

    In this situation, Mylo returns NaN and issues an
    ``UndefinedMetricWarning`` for the affected requested class.

    Examples
    --------
    Calculate recall for every class in a binary classification
    problem.

    >>> from mylo.metrics import recall_score
    >>> y_true = [1, 0, 1, 1, 0]
    >>> y_pred = [1, 0, 0, 1, 0]
    >>> recall_score(y_true, y_pred).round(4)
    array([1.    , 0.6667])

    Calculate recall for a specific positive class.

    >>> round(recall_score(y_true, y_pred, positive_label=1), 4)
    0.6667
    >>> recall_score(y_true, y_pred, positive_label=0)
    1.0

    Calculate recall for a multiclass classification problem.

    >>> y_true = [0, 1, 2, 1, 2]
    >>> y_pred = [0, 2, 2, 1, 0]
    >>> recall_score(y_true, y_pred)
    array([1. , 0.5, 0.5])

    Calculate recall using string class labels.

    >>> y_true = ["Cat", "Dog", "Cat", "Bird", "Dog"]
    >>> y_pred = ["Cat", "Dog", "Dog", "Bird", "Cat"]
    >>> recall_score(y_true, y_pred)
    array([1. , 0.5, 0.5])
    >>> recall_score(y_true, y_pred, positive_label="Dog")
    0.5
    """
    class_labels, counts = _prepare_classification_counts(y_true, y_pred)
    true_positives = counts[:, 0]
    false_negatives = counts[:, 2]

    return _divide_scores(
        numerator=true_positives,
        denominator=true_positives + false_negatives,
        class_labels=class_labels,
        positive_label=positive_label,
        metric_name="Recall",
        reason="no actual samples belong to this class",
    )


def f1_score(y_true, y_pred, *, positive_label=None):
    r"""
    Calculate the harmonic mean of precision and recall.

    The F1 score measures the balance between precision and recall.
    It is especially useful when both false positives and false
    negatives are important considerations.

    Supports binary and multiclass classification using numerical,
    string or boolean class labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual class labels.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted class labels in the same sample order.

    positive_label : scalar or None, default=None
        Class label to treat as positive.

        If None, the F1 score is calculated independently for every
        observed class.

        If provided, only the F1 score of the specified class is
        returned. The label must appear in either ``y_true`` or
        ``y_pred``.

    Returns
    -------
    f1 : float or ndarray of shape (n_classes,)
        F1 score between 0 and 1 for each requested class.

        If ``positive_label`` is None, an array of F1 scores is
        returned in sorted class order. Otherwise, a single float
        is returned.

    Raises
    ------
    InvalidShapeError
        If either target input is empty, has an invalid shape, or
        the sample counts or pandas indexes do not match.

    InvalidParameterError
        If positive_label is invalid, incompatible with the target
        labels or absent from both target inputs.

    ValueError
        If target labels are missing, non-finite, unsupported or
        contain incompatible label types.

    See Also
    --------
    precision_score : Calculate the proportion of correct positive predictions.
    recall_score : Calculate the proportion of actual positives identified.
    confusion_matrix : Count actual and predicted class combinations.

    Notes
    -----
    The F1 score is defined as the harmonic mean of precision
    and recall.

    .. math::

        F_1 = 2 \frac{P \cdot R}{P + R}

    where :math:`P` is precision and :math:`R` is recall.

    Substituting the definitions of precision and recall gives
    the equivalent classification count formula used by Mylo.

    .. math::

        F_1 = \frac{2TP}{2TP + FP + FN}

    where:

    - :math:`TP` is the number of true positives.
    - :math:`FP` is the number of false positives.
    - :math:`FN` is the number of false negatives.

    For multiclass classification, each class is evaluated
    independently by treating that class as positive and all
    remaining classes as negative.

    The harmonic mean gives greater influence to the lower of
    precision and recall. A high F1 score therefore requires both
    precision and recall to be high.

    An F1 score of 1 indicates perfect precision and recall.
    An F1 score of 0 indicates that no true positives were
    identified for the requested class.

    Calculating the F1 score directly from classification counts
    allows Mylo to return zero when a class appears exclusively
    in the actual or predicted labels, even when precision or
    recall is individually undefined.

    The F1 score does not account for true negatives.

    Examples
    --------
    Calculate F1 scores for every class in a binary classification
    problem.

    >>> from mylo.metrics import f1_score
    >>> y_true = [1, 0, 1, 1, 0]
    >>> y_pred = [1, 0, 0, 1, 0]
    >>> f1_score(y_true, y_pred)
    array([0.8, 0.8])

    Calculate the F1 score for a specific positive class.

    >>> f1_score(y_true, y_pred, positive_label=1)
    0.8

    Calculate F1 scores for a multiclass classification problem.

    >>> y_true = [0, 1, 2, 1, 2]
    >>> y_pred = [0, 2, 2, 1, 0]
    >>> f1_score(y_true, y_pred).round(4)
    array([0.6667, 0.6667, 0.5   ])

    Calculate F1 scores using string class labels.

    >>> y_true = ["Cat", "Dog", "Cat", "Bird", "Dog"]
    >>> y_pred = ["Cat", "Dog", "Dog", "Bird", "Cat"]
    >>> f1_score(y_true, y_pred)
    array([1. , 0.5, 0.5])
    >>> f1_score(y_true, y_pred, positive_label="Dog")
    0.5

    Calculate the F1 score for a class that was never predicted.

    >>> y_true = [0, 0, 1, 1]
    >>> y_pred = [0, 0, 0, 0]
    >>> f1_score(y_true, y_pred, positive_label=1)
    0.0
    """
    class_labels, counts = _prepare_classification_counts(y_true, y_pred)
    true_positives = counts[:, 0]
    false_positives = counts[:, 1]
    false_negatives = counts[:, 2]

    return _divide_scores(
        numerator=2 * true_positives,
        denominator=2 * true_positives + false_positives + false_negatives,
        class_labels=class_labels,
        positive_label=positive_label,
        metric_name="F1 score",
        reason="no actual or predicted samples belong to this class",
    )


def _validate_label_values(values, reference, parameter):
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
    actual, predicted = validate_classification_targets(y_true, y_pred)

    # Python scalars keep large integers distinct from nearby floating-point values
    actual_values = actual.tolist()
    predicted_values = predicted.tolist()
    observed = set(actual_values).union(predicted_values)

    if labels is None:
        class_labels = validate_classification_y(sorted(observed))
    else:
        class_labels = _validate_label_values(labels, actual, "labels")

        if len(set(class_labels.tolist())) != len(class_labels):
            raise InvalidParameterError("labels must contain unique class labels.")

        missing = observed.difference(class_labels.tolist())

        if missing:
            raise InvalidParameterError(
                "labels must include every actual and predicted class. "
                f"Missing classes: {sorted(missing)!r}."
            )

    class_indices = {label: index for index, label in enumerate(class_labels.tolist())}

    actual_indices = np.array([class_indices[v] for v in actual_values], dtype=np.intp)
    predicted_indices = np.array(
        [class_indices[v] for v in predicted_values], dtype=np.intp
    )

    return class_labels, actual_indices, predicted_indices


def _prepare_classification_counts(y_true, y_pred):
    class_labels, actual, predicted = _encode_targets(y_true, y_pred)
    n_classes = len(class_labels)

    # Count the diagonal and the row/column totals without allocating a
    # square matrix when only per-class scores are needed.
    true_positives = np.bincount(actual[actual == predicted], minlength=n_classes)
    false_positives = np.bincount(predicted, minlength=n_classes) - true_positives
    false_negatives = np.bincount(actual, minlength=n_classes) - true_positives
    true_negatives = actual.size - true_positives - false_positives - false_negatives

    counts = np.stack(
        (true_positives, false_positives, false_negatives, true_negatives), axis=1
    )

    return class_labels, counts


def _positive_index(class_labels, positive_label):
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
    # Select before dividing so an unrelated class never triggers a warning.
    if positive_label is not None:
        index = _positive_index(class_labels, positive_label)
        numerator = numerator[index : index + 1]
        denominator = denominator[index : index + 1]
        class_labels = class_labels[index : index + 1]

    # Initialize scores as undefined
    scores = np.full(denominator.shape, np.nan, dtype=np.float64)

    # Calculate scores only where division is defined.
    valid = denominator != 0
    np.divide(numerator, denominator, out=scores, where=valid)

    # Issue a warning for each undefined metric
    for label in class_labels[~valid].tolist():
        warnings.warn(
            f"{metric_name} is undefined for class {label!r} because {reason}. "
            "Returning NaN.",
            UndefinedMetricWarning,
            stacklevel=3,
        )

    if positive_label is not None:
        return scores.item()

    return scores
