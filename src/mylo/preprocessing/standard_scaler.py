import numpy as np

from mylo._validation import get_feature_names, validate_X
from mylo.exceptions import InvalidShapeError, NotTrainedError


class StandardScaler:
    r"""
    Standardize each feature using its training mean and population standard deviation.

    Attributes
    ----------
    means_ : ndarray
        Training mean of each feature.
    standard_deviations_ : ndarray
        Population standard deviation of each feature.
    scaling_factors_ : ndarray
        Divisors used for scaling. Constant features use 1 instead of 0.
    n_features_ : int
        Number of training features.
    feature_names_ : tuple or None
        Training column names, when available.

    Notes
    -----
    For a feature with nonzero standard deviation, the standardized
    value tells you how many standard deviations it is above or below
    the training mean.

    .. math::

        z = \frac{x - \mu}{\sigma}

    Learn statistics on training data only. Reuse them for new samples.

    Examples
    --------
    >>> from mylo.preprocessing import StandardScaler
    >>> scaler = StandardScaler()
    >>> scaler.learn_transform([160, 180]).tolist()
    [[-1.0], [1.0]]
    >>> scaler.transform([190]).tolist()
    [[2.0]]
    """

    def __init__(self):
        self.means_ = None
        self.standard_deviations_ = None
        self.scaling_factors_ = None
        self.n_features_ = None
        self.feature_names_ = None

    def learn(self, X):
        """
        Learn each feature's mean and population standard deviation.

        X must contain at least two training samples. A flat list
        represents multiple samples of one feature.

        If learning fails, the previous statistics are preserved.
        """
        feature_names = get_feature_names(X)
        features = validate_X(X)

        if len(features) < 2:
            raise InvalidShapeError("StandardScaler requires at least two samples.")

        # Calculate feature statistics
        means, standard_deviations = self._calculate_statistics(features)

        # Prevent division by zero for constant features
        scaling_factors = np.where(standard_deviations == 0, 1.0, standard_deviations)

        # Store learned statistics
        self.means_ = means
        self.standard_deviations_ = standard_deviations
        self.scaling_factors_ = scaling_factors
        self.n_features_ = features.shape[1]
        self.feature_names_ = feature_names

    def transform(self, X):
        r"""
        Standardize new samples using the training mean and scaling factor.

        Supply features in training order. A flat input represents multiple
        samples for one feature or one sample for multiple features.

        Returns a 2D NumPy array. New data need not have a mean of zero.

        Examples
        --------
        >>> from mylo.preprocessing import StandardScaler
        >>> scaler = StandardScaler()
        >>> scaler.learn([[160, 40000], [180, 60000]])
        >>> scaler.transform([190, 45000]).tolist()
        [[2.0, -0.5]]
        """
        self._check_learned()

        features = validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

        with np.errstate(over="ignore"):
            centered = features - self.means_
            scaled = centered / self.scaling_factors_

            # If subtraction overflowed, divide each term first
            rows, cols = np.where(np.isinf(centered))
            scale = self.scaling_factors_[cols]
            scaled[rows, cols] = (
                features[rows, cols] / scale - self.means_[cols] / scale
            )

        if not np.isfinite(scaled).all():
            raise ValueError(
                "Standardization produced non-finite values. "
                "Input values may be too large relative to the scaling factors."
            )

        return scaled

    def learn_transform(self, X):
        """
        Learn statistics from the training data and return its standardized values.

        Use transform() on validation and test data to avoid data leakage.

        Examples
        --------
        >>> from mylo.preprocessing import StandardScaler
        >>> scaler = StandardScaler()
        >>> scaler.learn_transform([[1, 10], [3, 10]]).tolist()
        [[-1.0, 0.0], [1.0, 0.0]]
        """
        self.learn(X)
        return self.transform(X)

    def inverse_transform(self, X_scaled):
        r"""
        Restore standardized features to their original units.

        .. math::

            x = zs + \mu

        Returns a 2D NumPy array. Small rounding differences are possible.

        Examples
        --------
        >>> from mylo.preprocessing import StandardScaler
        >>> scaler = StandardScaler()
        >>> scaler.learn([[160, 40000], [180, 60000]])
        >>> scaler.inverse_transform([2, -0.5]).tolist()
        [[190.0, 45000.0]]
        """
        self._check_learned()

        scaled = validate_X(
            X_scaled, n_features=self.n_features_, feature_names=self.feature_names_
        )

        with np.errstate(over="ignore"):
            unscaled = scaled * self.scaling_factors_
            restored = unscaled + self.means_

            # If multiplication overflowed, add the scaled mean first.
            rows, cols = np.where(np.isinf(unscaled))
            scale = self.scaling_factors_[cols]
            restored[rows, cols] = scale * (
                scaled[rows, cols] + self.means_[cols] / scale
            )

        if not np.isfinite(restored).all():
            raise ValueError(
                "Inverse standardization produced non-finite values. "
                "Restored values may exceed the supported numerical range."
            )

        return restored

    @staticmethod
    def _calculate_statistics(X):
        """Compute each column's mean and population standard deviation."""

        # Use a power of two to keep calculations in a safe numerical range
        _, exponents = np.frexp(np.max(np.abs(X), axis=0))
        scale = 2.0 ** (exponents - 1)

        # Calculate statistics and restore their original scale
        with np.errstate(over="ignore", under="ignore"):
            scaled = X / scale
            means = np.mean(scaled, axis=0) * scale
            standard_deviations = np.std(scaled, axis=0) * scale

        # Correct floating-point rounding for constant features
        constant = np.all(X == X[0], axis=0)
        means[constant] = X[0, constant]
        standard_deviations[constant] = 0.0

        # Reject unrepresentable statistics
        if not (np.isfinite(means).all() and np.isfinite(standard_deviations).all()):
            raise ValueError("Could not compute finite feature statistics.")

        if np.any((standard_deviations == 0) & ~constant):
            raise ValueError(
                "A non-constant feature's standard deviation is too small to represent."
            )

        return means, standard_deviations

    def _check_learned(self):
        if self.means_ is None or self.scaling_factors_ is None:
            raise NotTrainedError(
                "StandardScaler must learn feature statistics before transforming data. "
                "Call learn() or learn_transform() first."
            )
