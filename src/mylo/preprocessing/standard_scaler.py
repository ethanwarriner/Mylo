import numpy as np

from mylo._validation import get_feature_names, validate_X
from mylo.exceptions import InvalidShapeError, NotTrainedError


class StandardScaler:
    r"""
    Standardize features by removing the mean and scaling to unit variance.

    Standardization transforms numerical features so that non-constant
    features in the training data have approximately zero mean and unit
    standard deviation.

    Each feature is standardized independently using statistics learned
    from the training data. These statistics can then be applied to new
    samples without recalculating them.

    Attributes
    ----------
    means_ : ndarray of shape (n_features,) or None
        Mean of each feature in the training data.

    standard_deviations_ : ndarray of shape (n_features,) or None
        Population standard deviation of each training feature.

    scaling_factors_ : ndarray of shape (n_features,) or None
        Values used to divide centered features during standardization.
        Equal to the learned standard deviations, except for constant
        features, which use a scaling factor of 1.

    n_features_ : int or None
        Number of input features observed during learning.

    feature_names_ : tuple or None
        Feature names recorded during learning, when available.

    Notes
    -----
    For each feature :math:`j`, the population mean is calculated as

    .. math::

        \mu_j = \frac{1}{n}\sum_{i=1}^{n} x_{ij}

    The population standard deviation is calculated as

    .. math::

        \sigma_j =
        \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_{ij} - \mu_j)^2}

    where :math:`n` is the number of training samples and
    :math:`x_{ij}` is the value of feature :math:`j` for sample
    :math:`i`.

    Each feature value is standardized using

    .. math::

        z_{ij} = \frac{x_{ij} - \mu_j}{s_j}

    where the scaling factor :math:`s_j` is defined as

    .. math::

        s_j =
        \begin{cases}
            \sigma_j & \text{if } \sigma_j > 0 \\
            1 & \text{if } \sigma_j = 0
        \end{cases}

    Constant training features are therefore transformed to zero
    without dividing by zero.

    To prevent data leakage, learn feature statistics using only the
    training data. Apply the same learned statistics to validation
    and testing data.

    A successful call to ``learn()`` replaces all previously learned
    statistics.

    Examples
    --------
    Learn feature statistics and standardize training data.

    >>> from mylo.preprocessing import StandardScaler
    >>> X_train = [[160, 40000], [180, 60000]]
    >>> scaler = StandardScaler()
    >>> scaler.learn_transform(X_train)
    array([[-1., -1.],
           [ 1.,  1.]])

    Inspect the learned statistics.

    >>> scaler.means_
    array([  170., 50000.])
    >>> scaler.standard_deviations_
    array([   10., 10000.])

    Transform new samples using the training statistics.

    >>> X_test = [[190, 45000]]
    >>> X_scaled = scaler.transform(X_test)
    >>> X_scaled
    array([[ 2. , -0.5]])

    Restore the original feature values.

    >>> scaler.inverse_transform(X_scaled)
    array([[  190., 45000.]])
    """

    def __init__(self):
        self.means_ = None
        self.standard_deviations_ = None
        self.scaling_factors_ = None
        self.n_features_ = None
        self.feature_names_ = None

    def learn(self, X):
        """
        Learn the mean and population standard deviation of each feature.

        Calculate and store the feature statistics required to standardize
        new samples and restore standardized data to its original scale.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. Accepts Python lists, NumPy arrays and
            pandas DataFrames or Series.

            Each row represents a sample and each column represents a
            feature. One-dimensional inputs are interpreted as multiple
            samples with a single feature.

            At least two samples are required.

        Raises
        ------
        InvalidShapeError
            If X is empty, has an unsupported number of dimensions or
            contains fewer than two samples.

        FeatureMismatchError
            If X contains duplicate feature names.

        ValueError
            If X contains non-numerical or non-finite values, or if the
            calculated feature statistics cannot be represented reliably
            within the supported numerical range.

        Notes
        -----
        Feature statistics are calculated independently for each column
        using the population standard deviation (``ddof=0``).

        Constant features retain their true standard deviation of zero
        but receive a scaling factor of 1 to prevent division by zero.

        Calling this method again replaces the previously learned
        statistics. If learning fails, the previously learned statistics
        remain unchanged.

        This method does not transform or modify the input data.

        Examples
        --------
        Learn statistics from a dataset containing two features.

        >>> from mylo.preprocessing import StandardScaler
        >>> X = [[1, 10], [3, 30], [5, 50]]
        >>> scaler = StandardScaler()
        >>> scaler.learn(X)

        Inspect the learned feature statistics.

        >>> scaler.means_
        array([ 3., 30.])
        >>> scaler.standard_deviations_.round(4)
        array([ 1.633 , 16.3299])
        >>> scaler.n_features_
        2

        Learn statistics from a dataset containing a constant feature.

        >>> scaler.learn([[1, 10], [3, 10]])
        >>> scaler.standard_deviations_
        array([1., 0.])
        >>> scaler.scaling_factors_
        array([1., 1.])
        """
        feature_names = get_feature_names(X)
        X = validate_X(X)

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise InvalidShapeError(
                "StandardScaler requires at least two samples to learn  "
                f"feature statistics. Received {n_samples} sample(s)."
            )

        # Calculate feature statistics
        means, standard_deviations = self._calculate_statistics(X)

        # Prevent division by zero for constant features
        scaling_factors = np.where(standard_deviations == 0, 1.0, standard_deviations)

        # Store learned attributes after all calculations succeed
        self.means_ = means
        self.standard_deviations_ = standard_deviations
        self.scaling_factors_ = scaling_factors
        self.n_features_ = n_features
        self.feature_names_ = feature_names

    def transform(self, X):
        r"""
        Standardize features using previously learned statistics.

        Subtract the learned mean from each feature and divide the result
        by its corresponding scaling factor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Features to standardize. Accepts Python lists, NumPy arrays
            and pandas DataFrames or Series.

            The number of features must match the number observed during
            learning.

            For a single-feature scaler, one-dimensional inputs represent
            multiple samples. For a multi-feature scaler, one-dimensional
            inputs represent a single sample.

            When both learning and transformation inputs contain feature
            names, the names and their order must match.

        Returns
        -------
        X_scaled : ndarray of shape (n_samples, n_features)
            Standardized feature matrix.

        Raises
        ------
        NotTrainedError
            If the scaler has not learned feature statistics.

        InvalidShapeError
            If X is empty or has an unsupported number of dimensions.

        FeatureMismatchError
            If the number, names or order of features are incompatible
            with the learned statistics, or feature names are duplicated.

        ValueError
            If X contains non-numerical or non-finite values, or if
            standardization produces non-finite values.

        Notes
        -----
        Each feature value is standardized using

        .. math::

            z_{ij} = \frac{x_{ij} - \mu_j}{s_j}

        where :math:`\mu_j` is the learned mean and :math:`s_j` is the
        learned scaling factor for feature :math:`j`.

        The learned statistics remain unchanged during transformation.

        Standardized testing data may have a non-zero mean or a standard
        deviation different from 1 because it is transformed using
        statistics learned from the training data.

        Examples
        --------
        Learn feature statistics from training data.

        >>> from mylo.preprocessing import StandardScaler
        >>> X_train = [[160, 40000], [180, 60000]]
        >>> scaler = StandardScaler()
        >>> scaler.learn(X_train)

        Standardize the training data.

        >>> scaler.transform(X_train)
        array([[-1., -1.],
               [ 1.,  1.]])

        Standardize multiple new samples.

        >>> X_test = [[170, 50000], [190, 70000]]
        >>> scaler.transform(X_test)
        array([[0., 0.],
               [2., 2.]])

        Standardize a single sample with multiple features.

        >>> scaler.transform([190, 45000])
        array([[ 2. , -0.5]])
        """
        self._check_learned()

        X = validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

        with np.errstate(over="ignore"):
            centered = X - self.means_
            X_scaled = centered / self.scaling_factors_

            # Identify elements where subtraction overflowed
            rows, columns = np.where(np.isinf(centered))

            # Recalculate affected elements using an equivalent equation
            if rows.size > 0:
                X_scaled[rows, columns] = (
                    X[rows, columns] / self.scaling_factors_[columns]
                    - self.means_[columns] / self.scaling_factors_[columns]
                )

        if not np.isfinite(X_scaled).all():
            raise ValueError(
                "Standardization produced non-finite values. "
                "Input values may be too large relative to the scaling factors."
            )

        return X_scaled

    def learn_transform(self, X):
        """
        Learn feature statistics and standardize the training data.

        Combines learning and transformation into a single operation.
        The learned statistics are stored for subsequent transformations
        and inverse transformations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. Accepts Python lists, NumPy arrays and
            pandas DataFrames or Series.

            One-dimensional inputs are interpreted as multiple samples
            with a single feature.

            At least two samples are required.

        Returns
        -------
        X_scaled : ndarray of shape (n_samples, n_features)
            Standardized training feature matrix.

        Raises
        ------
        InvalidShapeError
            If X is empty, has an unsupported number of dimensions or
            contains fewer than two samples.

        FeatureMismatchError
            If X contains duplicate feature names.

        ValueError
            If X contains non-numerical or non-finite values, or if
            learning or standardization produces invalid numerical results.

        See Also
        --------
        learn : Learn feature statistics without transforming the data.
        transform : Standardize data using previously learned statistics.
        inverse_transform : Restore standardized data to its original scale.

        Notes
        -----
        Calling ``learn_transform(X)`` is equivalent to

        .. code-block:: python

            scaler.learn(X)
            X_scaled = scaler.transform(X)

        Each successful call replaces the previously learned statistics.

        To prevent data leakage, use this method only on training data.
        Use ``transform()`` to standardize validation and testing data
        using the same learned statistics.

        Examples
        --------
        Learn feature statistics and standardize training data in one step.

        >>> from mylo.preprocessing import StandardScaler
        >>> X_train = [[160, 40000], [180, 60000]]
        >>> scaler = StandardScaler()
        >>> X_train_scaled = scaler.learn_transform(X_train)
        >>> X_train_scaled
        array([[-1., -1.],
               [ 1.,  1.]])

        Use the learned statistics to standardize testing data.

        >>> X_test = [[170, 50000], [190, 70000]]
        >>> scaler.transform(X_test)
        array([[0., 0.],
               [2., 2.]])
        """
        self.learn(X)
        return self.transform(X)

    def inverse_transform(self, X_scaled):
        r"""
        Restore standardized features to their original scale.

        Reverse standardization by multiplying each standardized feature
        by its learned scaling factor and adding its learned mean.

        Parameters
        ----------
        X_scaled : array-like of shape (n_samples, n_features) or (n_samples,)
            Standardized features to restore. Accepts Python lists,
            NumPy arrays and pandas DataFrames or Series.

            The number of features must match the number observed during
            learning.

            For a single-feature scaler, one-dimensional inputs represent
            multiple samples. For a multi-feature scaler, one-dimensional
            inputs represent a single sample.

            When both learning and inverse transformation inputs contain
            feature names, the names and their order must match.

        Returns
        -------
        X : ndarray of shape (n_samples, n_features)
            Feature matrix restored to its original scale.

        Raises
        ------
        NotTrainedError
            If the scaler has not learned feature statistics.

        InvalidShapeError
            If X_scaled is empty or has an unsupported number of dimensions.

        FeatureMismatchError
            If the number, names or order of features are incompatible
            with the learned statistics, or feature names are duplicated.

        ValueError
            If X_scaled contains non-numerical or non-finite values, or
            if inverse transformation produces non-finite values.

        See Also
        --------
        transform : Standardize data using previously learned statistics.

        Notes
        -----
        Each standardized feature value is restored using

        .. math::

            x_{ij} = z_{ij}s_j + \mu_j

        where :math:`z_{ij}` is the standardized feature value,
        :math:`s_j` is the learned scaling factor and :math:`\mu_j`
        is the learned mean for feature :math:`j`.

        The same learned statistics used during standardization must
        be used during inverse transformation to recover the original
        feature values.

        Small numerical differences may occur due to floating-point
        rounding.

        Examples
        --------
        Learn feature statistics and standardize training data.

        >>> from mylo.preprocessing import StandardScaler
        >>> X_train = [[160, 40000], [180, 60000]]
        >>> scaler = StandardScaler()
        >>> X_scaled = scaler.learn_transform(X_train)
        >>> X_scaled
        array([[-1., -1.],
               [ 1.,  1.]])

        Restore the original training data.

        >>> scaler.inverse_transform(X_scaled)
        array([[  160., 40000.],
               [  180., 60000.]])

        Restore a single standardized sample.

        >>> scaler.inverse_transform([2, -0.5])
        array([[  190., 45000.]])
        """
        self._check_learned()

        X_scaled = validate_X(
            X_scaled, n_features=self.n_features_, feature_names=self.feature_names_
        )

        with np.errstate(over="ignore"):
            unscaled = X_scaled * self.scaling_factors_
            X = unscaled + self.means_

            # Identify elements where multiplication overflowed
            rows, columns = np.where(np.isinf(unscaled))

            # Recalculate affected elements using an equivalent equation
            if rows.size > 0:
                X[rows, columns] = self.scaling_factors_[columns] * (
                    X_scaled[rows, columns]
                    + self.means_[columns] / self.scaling_factors_[columns]
                )

        if not np.isfinite(X).all():
            raise ValueError(
                "Inverse standardization produced non-finite values. "
                "Restored values may exceed the supported numerical range."
            )

        return X

    @staticmethod
    def _calculate_statistics(X):
        # Extract a binary exponent for each feature
        magnitudes = np.max(np.abs(X), axis=0)
        _, exponents = np.frexp(magnitudes)

        # Temporarily rescale features using powers of two
        X_rescaled = np.ldexp(X, -exponents)

        # Calculate statistics and restore their original magnitudes
        with np.errstate(over="ignore", under="ignore"):
            means = np.ldexp(np.mean(X_rescaled, axis=0), exponents)
            standard_deviations = np.ldexp(np.std(X_rescaled, axis=0), exponents)

        # Prevent floating-point rounding errors for constant features
        constant = np.all(X == X[0], axis=0)
        means[constant] = X[0, constant]
        standard_deviations[constant] = 0.0

        # Verify calculated statistics are finite
        if not (np.isfinite(means).all() and np.isfinite(standard_deviations).all()):
            raise ValueError("Could not compute finite feature statistics.")

        # Detect standard deviations that underflowed to zero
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
