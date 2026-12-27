import math

import numpy as np

from mylo._validation import _check_indexes, validate_classification_y
from mylo.exceptions import InvalidParameterError, InvalidShapeError


def _stratified_indices(labels, n_test, rng):
    """Split row indices while preserving class proportions and keeping
    every class represented in both sets."""

    classes, class_indices, class_counts = np.unique(
        labels, return_inverse=True, return_counts=True
    )

    n_samples = len(labels)
    n_classes = len(classes)

    # Check whether stratification is possible
    if np.any(class_counts < 2):
        raise InvalidParameterError("Each class needs at least two samples.")

    if min(n_test, n_samples - n_test) < n_classes:
        raise InvalidParameterError(
            f"Both sets need at least {n_classes} samples to include every class."
        )

    # Calculate the ideal number of test samples per class
    ideal_test_counts = class_counts * n_test / n_samples

    # Convert fractional counts into whole numbers
    test_counts = np.floor(ideal_test_counts).astype(int)

    # Guarantee at least one sample per class in each set
    test_counts = np.clip(test_counts, 1, class_counts - 1)

    # Add a sample to the most underrepresented eligible class
    while test_counts.sum() < n_test:
        can_add = test_counts < class_counts - 1
        deficits = ideal_test_counts - test_counts
        index = np.argmax(np.where(can_add, deficits, -np.inf))
        test_counts[index] += 1

    # Remove a sample from the most overrepresented eligible class
    while test_counts.sum() > n_test:
        can_remove = test_counts > 1
        excess = test_counts - ideal_test_counts
        index = np.argmax(np.where(can_remove, excess, -np.inf))
        test_counts[index] -= 1

    # Collect training and testing indices
    train_indices = []
    test_indices = []

    for class_index, n_class_test in enumerate(test_counts):
        # Find every sample belonging to the current class
        sample_indices = np.flatnonzero(class_indices == class_index)

        # Randomize the samples within this class
        rng.shuffle(sample_indices)

        # Assign samples to their respective sets
        test_indices.extend(sample_indices[:n_class_test])
        train_indices.extend(sample_indices[n_class_test:])

    # Mix the classes within each set
    return rng.permutation(train_indices), rng.permutation(test_indices)


def _take_rows(data, indices):
    """Extract selected rows while preserving the original data type."""

    if hasattr(data, "iloc"):
        return data.iloc[indices]

    if isinstance(data, list):
        return [data[i] for i in indices]

    return data[indices]


def train_test_split(
    X,
    y,
    *,
    test_size=0.2,
    shuffle=True,
    random_state=None,
    stratify=None,
):
    r"""
    Split features and targets into training and testing sets.

    Parameters
    ----------
    X : array-like
        Input features.

    y : array-like
        Corresponding target values.

    test_size : float or int, default=0.2
        Proportion or number of samples reserved for testing.

    shuffle : bool, default=True
        Shuffle observations before splitting.

    random_state : int or None, default=None
        Random seed for reproducible splits.

    stratify : array-like of shape (n_samples,) or None, default=None
        Class labels used to preserve class proportions.
        Requires shuffle=True.

    Returns
    -------
    X_train, y_train, X_test, y_test
        Training and testing features and targets.

    Raises
    ------
    InvalidShapeError
        If sample counts or pandas indexes do not match.

    InvalidParameterError
        If the requested split is invalid or impossible.

    ValueError
        If stratification labels contain invalid values.

    Notes
    -----
    For a testing proportion :math:`p` and :math:`n` samples,
    the number of testing observations is

    .. math::

        n_{\text{test}} = \lceil np \rceil

    For stratified splitting, the ideal number of testing
    observations from each class is

    .. math::

        t_i = \frac{n_i}{n} n_{\text{test}}

    where :math:`n_i` is the number of observations in class
    :math:`i`.

    Examples
    --------
    Split a dataset without shuffling.

    >>> from mylo.model_selection import train_test_split
    >>> X = [1, 2, 3, 4, 5]
    >>> y = [2, 4, 6, 8, 10]
    >>> train_test_split(X, y, test_size=0.4, shuffle=False)
    ([1, 2, 3], [2, 4, 6], [4, 5], [8, 10])
    """

    n_samples = len(X)

    # Validate sample counts
    if n_samples != len(y) or n_samples < 2:
        raise InvalidShapeError("X and y must have equal lengths of at least two.")

    _check_indexes(X, y, "X and y")

    # Determine the number of test samples
    if isinstance(test_size, (bool, np.bool_)):
        raise InvalidParameterError("test_size cannot be a boolean.")

    if isinstance(test_size, (int, np.integer)):
        n_test = int(test_size)

    elif isinstance(test_size, (float, np.floating)) and 0 < test_size < 1:
        n_test = math.ceil(n_samples * test_size)

    else:
        raise InvalidParameterError(
            "Use an integer count or a fraction between 0 and 1 for test_size."
        )

    if not 0 < n_test < n_samples:
        raise InvalidParameterError("Both sets must contain at least one sample.")

    if stratify is not None and not shuffle:
        raise InvalidParameterError("Stratification requires shuffle=True.")

    # Initialize the random number generator
    if shuffle:
        rng = np.random.default_rng(random_state)

    # Stratified split
    if stratify is not None:
        _check_indexes(X, stratify, "X and stratify")
        _check_indexes(y, stratify, "y and stratify")

        labels = validate_classification_y(stratify, n_samples=n_samples)

        train_indices, test_indices = _stratified_indices(labels, n_test, rng)

    # Regular split
    else:
        indices = rng.permutation(n_samples) if shuffle else np.arange(n_samples)

        n_train = n_samples - n_test
        train_indices = indices[:n_train]
        test_indices = indices[n_train:]

    # Extract the corresponding samples
    X_train = _take_rows(X, train_indices)
    y_train = _take_rows(y, train_indices)

    X_test = _take_rows(X, test_indices)
    y_test = _take_rows(y, test_indices)

    return X_train, y_train, X_test, y_test
