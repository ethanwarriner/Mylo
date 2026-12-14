import math

import numpy as np

from mylo._validation import _check_indexes, validate_classification_y
from mylo.exceptions import InvalidParameterError, InvalidShapeError


def _stratified_indices(labels, n_test, rng):
    """Return training and testing row positions with every class in both."""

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

    # Calculate how far each class is from its ideal allocation
    remainders = ideal_test_counts - test_counts
    remaining_samples = n_test - test_counts.sum()

    # Distribute any missing test samples
    while remaining_samples > 0:
        can_add = test_counts < (class_counts - 1)
        masked_remainders = np.where(can_add, remainders, -np.inf)
        largest_index = np.argmax(masked_remainders)

        test_counts[largest_index] += 1
        remainders[largest_index] -= 1
        remaining_samples -= 1

    # Remove any excess test samples
    while remaining_samples < 0:
        can_remove = test_counts > 1
        masked_remainders = np.where(can_remove, remainders, np.inf)
        smallest_index = np.argmin(masked_remainders)

        test_counts[smallest_index] -= 1
        remainders[smallest_index] += 1
        remaining_samples += 1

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
    """Select rows by position while preserving the input container."""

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
    Split a dataset into training and testing sets.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features) or (n_samples,)
        Input feature data.

    y : array-like of shape (n_samples,)
        Target values corresponding to each sample.

    test_size : float or int, default=0.2
        If a float, the proportion of samples reserved for testing.
        Must be strictly between 0 and 1.

        If an integer, the exact number of samples reserved for testing.

    shuffle : bool, default=True
        Whether to shuffle samples before splitting.

    random_state : int or None, default=None
        Seed used by the random number generator.
        Providing the same integer produces reproducible splits.

    stratify : array-like of shape (n_samples,) or None, default=None
        Class labels used to approximately preserve class proportions
        across the training and testing sets.

        Requires shuffle=True.

    Returns
    -------
    X_train : array-like
        Training features.

    y_train : array-like
        Training targets.

    X_test : array-like
        Testing features.

    y_test : array-like
        Testing targets.

    Raises
    ------
    InvalidShapeError
        If input sample counts or pandas indexes do not match.

    InvalidParameterError
        If the test size is invalid or the requested stratified
        split is impossible.

    ValueError
        If stratification labels contain invalid values.

    Notes
    -----
    When test_size is a fraction, the number of testing samples
    is calculated as

    .. math::

        n_{\text{test}} = \lceil n \cdot p \rceil

    where :math:`n` is the total number of samples and
    :math:`p` is the requested testing proportion.

    The remaining samples form the training set.

    .. math::

        n_{\text{train}} = n - n_{\text{test}}

    For stratified splitting, the ideal number of testing samples
    belonging to class :math:`i` is

    .. math::

        t_i = \frac{n_i}{n} \cdot n_{\text{test}}

    where :math:`n_i` is the number of samples belonging to
    class :math:`i`.

    Integer allocations are adjusted to achieve the requested test
    size while preserving at least one sample from each class in
    both sets.

    Examples
    --------
    Split a dataset without shuffling.

    >>> from mylo.model_selection import train_test_split
    >>> X = [1, 2, 3, 4, 5]
    >>> y = [2, 4, 6, 8, 10]
    >>> X_train, y_train, X_test, y_test = train_test_split(
    ...     X, y, test_size=0.4, shuffle=False
    ... )
    >>> X_train
    [1, 2, 3]
    >>> y_train
    [2, 4, 6]
    >>> X_test
    [4, 5]
    >>> y_test
    [8, 10]

    Create a reproducible stratified split.

    >>> X = [1, 2, 3, 4, 5, 6]
    >>> y = ["cat", "dog", "cat", "dog", "cat", "dog"]
    >>> X_train, y_train, X_test, y_test = train_test_split(
    ...     X, y, test_size=2, random_state=42, stratify=y
    ... )
    >>> sorted(y_test)
    ['cat', 'dog']
    """
    """Return X_train, y_train, X_test, y_test in that order."""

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
        if shuffle:
            indices = rng.permutation(n_samples)
        else:
            indices = np.arange(n_samples)

        n_train = n_samples - n_test

        train_indices = indices[:n_train]
        test_indices = indices[n_train:]

    # Extract the corresponding samples
    X_train = _take_rows(X, train_indices)
    y_train = _take_rows(y, train_indices)

    X_test = _take_rows(X, test_indices)
    y_test = _take_rows(y, test_indices)

    return X_train, y_train, X_test, y_test
