import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError


class LinearRegression:
    r"""
    Linear regression using ordinary least squares.

    Linear regression models the relationship between one or more
    input features and a continuous target variable.

    Attributes
    ----------
    coeffificents_ : ndarray of shape (n_features,) or None
        Learned coefficient associated with each input feature.

    intercept_ : float or None
        Constant term added to each prediction.

    n_features_ : int or None
        Number of features observed during training.

    feature_names_ : sequence or None
        Feature names recorded during training, when available.

    loss_history_ : list of float
        Recorded training losses. Empty when using ordinary
        least squares.

    Notes
    -----
    The linear regression prediction function is

    .. math::

        \hat{y} = w_1x_1 + w_2x_2 + \cdots + w_dx_d + b

    where :math:`w_j` is the coefficient associated with feature
    :math:`x_j` and :math:`b` is the intercept.

    In matrix form,

    .. math::

        \hat{\mathbf{y}} = X\mathbf{w} + b\mathbf{1}

    Examples
    --------
    >>> from mylo.regression import LinearRegression
    >>> model = LinearRegression()
    >>> model.train([1, 2, 3, 4], [3, 5, 7, 9])
    >>> model.predict([5, 6]).round(6)
    array([11., 13.])
    """

    def __init__(self):
        self.coefficients_ = None
        self.intercept_ = None
        self.n_features_ = None
        self.feature_names_ = None
        self.loss_history_ = []

    def train(self, X, y, *, solver="least_squares"):
        r"""
        Learn the coefficients and intercept from training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features. One-dimensional inputs are reshaped
            when their interpretation is unambiguous.

        y : array-like of shape (n_samples,) or (n_samples, 1)
            Continuous target values.

        solver : str, default="least_squares"
            Algorithm used to estimate the model parameters.

        Returns
        -------
        None
            Updates the model's learned attributes in place.

        Raises
        ------
        InvalidParameterError
            If the specified solver is unsupported.

        InvalidShapeError
            If the training data has incompatible dimensions,
            empty inputs or mismatched sample indexes.

        ValueError
            If the data cannot be converted to finite real numbers.

        Notes
        -----
        Ordinary least squares minimizes the residual sum of squares.

        .. math::

            \mathrm{RSS} = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2

        A column of ones is appended to the feature matrix so that
        the intercept can be estimated alongside the coefficients.

        .. math::

            \tilde{X} = [X \quad \mathbf{1}]

        The parameters are estimated by solving

        .. math::

            \hat{\boldsymbol{\theta}} =
            \underset{\boldsymbol{\theta}}{\arg\min}
            \left\|
            \tilde{X}\boldsymbol{\theta} - \mathbf{y}
            \right\|_2^2

        Mylo uses NumPy's least-squares solver to perform this
        calculation.

        Each successful training call replaces the previously
        learned parameters and resets the loss history.
        """
        # Validate solver
        if not isinstance(solver, str) or solver != "least_squares":
            raise InvalidParameterError(
                f"Expected solver='least_squares', received {solver!r}."
            )

        # Preserve feature names before NumPy conversion
        feature_names = get_feature_names(X)

        # Validate training data
        X, y = validate_X_y(X, y, task="regression")

        # Solver ordinary least squares
        X_augmented = np.column_stack((X, np.ones(X.shape[0])))

        parameters = np.linalg.lstsq(X_augmented, y, rcond=None)[0]

        # Store learned parameters
        self.n_features_ = X.shape[1]
        self.feature_names_ = feature_names
        self.coefficients_ = parameters[:-1]
        self.intercept_ = float(parameters[-1])
        self.loss_history_ = []

    def predict(self, X):
        r"""
        Predict continuous target values using the trained model.

        Parameters
        ----------
        X : array-like
            Input features with the same feature count and ordering
            used during training.

        Returns
        -------
        ndarray of shape (n_samples,)
            One predicted value per sample.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.

        FeatureMismatchError
            If the feature count or feature names are incompatible
            with the training data.

        InvalidShapeError
            If the input is empty or has invalid dimensions.

        ValueError
            If the input cannot be converted to finite real numbers.

        Notes
        -----
        Predictions are computed using

        .. math::

            \hat{\mathbf{y}} = X\mathbf{w} + b\mathbf{1}

        Each feature is multiplied by its learned coefficient.
        The resulting values are summed and the intercept is added.
        """
        # Ensure the model has been trained
        if self.coefficients_ is None or self.intercept_ is None:
            raise NotTrainedError(
                "The model must be trained before making predictions. "
                "Call train() first."
            )

        # Validate prediction data
        X = validate_X(
            X,
            n_features=self.n_features_,
            feature_names=self.feature_names_,
        )

        return X @ self.coefficients_ + self.intercept_


model = LinearRegression()

model.train([1, 2, 3, 4], [3, 5, 7, 9])

print(model.predict([5, 6]))
print(model.coefficients_)
print(model.intercept_)
print(model.n_features_)
print(model.feature_names_)
print(model.loss_history_)
