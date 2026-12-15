import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError
from mylo.metrics import mean_squared_error


class LinearRegression:
    r"""
    Linear regression using ordinary least squares or gradient descent.

    Linear regression models the relationship between one or more
    input features and a continuous target variable.

    Attributes
    ----------
    coefficients_ : ndarray of shape (n_features,) or None
        Learned coefficient associated with each input feature.

    intercept_ : float or None
        Constant term added to each prediction.

    n_features_ : int or None
        Number of features observed during training.

    feature_names_ : sequence or None
        Feature names recorded during training, when available.

    loss_history_ : list of float
        Training mean squared error recorded after each gradient
        descent update. Empty when using ordinary least squares.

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
    Train a model using ordinary least squares.

    >>> from mylo.regression import LinearRegression
    >>> model = LinearRegression()
    >>> model.train([1, 2, 3, 4], [3, 5, 7, 9])
    >>> model.predict([5, 6]).round(6)
    array([11., 13.])

    Train a model using gradient descent.

    >>> model.train(
    ...     [1, 2, 3, 4, 5],
    ...     [3, 5, 7, 9, 11],
    ...     solver="gradient_descent",
    ...     learning_rate=0.01,
    ...     epochs=5000,
    ... )
    >>> model.predict([6, 7, 8]).round(6)
    array([13., 15., 17.])
    """

    def __init__(self):
        self.coefficients_ = None
        self.intercept_ = None
        self.n_features_ = None
        self.feature_names_ = None
        self.loss_history_ = []

    def train(self, X, y, *, solver="least_squares", learning_rate=0.01, epochs=1000):
        r"""
        Learn the coefficients and intercept from training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. One-dimensional inputs are reshaped
            when their interpretation is unambiguous.

        y : array-like of shape (n_samples,) or (n_samples, 1)
            Continuous target values.

        solver : {"least_squares", "gradient_descent"}, default="least_squares"
            Algorithm used to estimate the model parameters.

            - "least_squares" solves the least-squares problem directly.
            - "gradient_descent" minimizes mean squared error through
              iterative full-batch parameter updates.

        learning_rate : float, default=0.01
            Positive, finite step size controlling the magnitude of
            each parameter update. Used only by gradient descent.

        epochs : int, default=1000
            Positive number of complete passes through the training
            dataset. Used only by gradient descent.

        Returns
        -------
        None
            Updates the model's learned attributes in place.

        Raises
        ------
        InvalidParameterError
            If the solver is unsupported or a gradient descent
            hyperparameter is invalid.

        InvalidShapeError
            If the training data has incompatible dimensions,
            empty inputs or mismatched sample indexes.

        ValueError
            If the data cannot be converted to finite real numbers.

        FloatingPointError
            If gradient descent produces non-finite predictions
            or loss values.

        Notes
        -----
        Ordinary least squares minimizes the residual sum of squares.

        .. math::

            \mathrm{RSS} = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2

        Gradient descent minimizes the mean squared error.

        .. math::

            J(\mathbf{w}, b) =
            \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2

        The gradients with respect to the coefficients and intercept
        are calculated using

        .. math::

            \nabla_{\mathbf{w}}J =
            \frac{2}{n}X^T(\hat{\mathbf{y}}-\mathbf{y})

        .. math::

            \frac{\partial J}{\partial b} =
            \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)

        Gradient descent initializes all parameters to zero and
        records the training loss after each update.

        Each successful training call replaces the previously
        learned parameters and resets the loss history.
        """
        # Validate solver
        if not isinstance(solver, str) or solver not in [
            "least_squares",
            "gradient_descent",
        ]:
            raise InvalidParameterError(
                f"Expected solver='least_squares' or solver='gradient_descent', received {solver!r}."
            )

        # Preserve feature names before NumPy conversion
        feature_names = get_feature_names(X)

        # Validate training data
        X, y = validate_X_y(X, y, task="regression")

        if solver == "least_squares":
            coefficients, intercept = self._least_squares(X, y)
            loss_history = []
        else:
            coefficients, intercept, loss_history = self._gradient_descent(
                X, y, learning_rate=learning_rate, epochs=epochs
            )

        # Store learned parameters
        self.n_features_ = X.shape[1]
        self.feature_names_ = feature_names
        self.coefficients_ = coefficients
        self.intercept_ = intercept
        self.loss_history_ = loss_history

    def _least_squares(self, X, y):
        """Estimate coefficients and intercept using ordinary least squares."""
        X_augmented = np.column_stack((X, np.ones(X.shape[0])))

        parameters = np.linalg.lstsq(X_augmented, y, rcond=None)[0]

        coefficients = parameters[:-1]
        intercept = float(parameters[-1])

        return coefficients, intercept

    def _gradient_descent(self, X, y, *, learning_rate, epochs):
        """Optimize coefficients and intercept using full-batch gradient descent."""
        # Validate epochs
        if (
            isinstance(epochs, (bool, np.timedelta64))
            or not isinstance(epochs, (int, np.integer))
            or epochs < 1
        ):
            raise InvalidParameterError("epochs must be a positive integer.")

        # Validate learning rate
        rate_error = "learning_rate must be a positive, finite number."

        if isinstance(learning_rate, (bool, np.timedelta64)) or not isinstance(
            learning_rate, (int, float, np.integer, np.floating)
        ):
            raise InvalidParameterError(rate_error)

        try:
            learning_rate = float(learning_rate)
        except OverflowError as exc:
            raise InvalidParameterError(rate_error) from exc

        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise InvalidParameterError(rate_error)

        # Initialize parameters
        n_samples, n_features = X.shape

        coefficients = np.zeros(n_features)
        intercept = 0.0
        loss_history = []

        # Initial predictions
        predictions = X @ coefficients + intercept

        with np.errstate(over="ignore", invalid="ignore"):
            for epoch in range(1, int(epochs) + 1):
                # Calculate prediction errors
                errors = predictions - y

                # Calculate gradients
                weight_gradient = (2 / n_samples) * (X.T @ errors)
                bias_gradient = (2 / n_samples) * np.sum(errors)

                # Update parameters
                coefficients -= learning_rate * weight_gradient
                intercept -= learning_rate * bias_gradient

                # Calculate updated predictions
                predictions = X @ coefficients + intercept

                if not np.isfinite(predictions).all():
                    raise FloatingPointError(
                        f"Non-finite predictions at epoch {epoch}. "
                        "Reduce learning_rate or scale your features."
                    )

                # Calculate and validate loss
                loss = mean_squared_error(y, predictions)

                if not np.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at epoch {epoch}. "
                        "Reduce learning_rate or scale your features."
                    )

                loss_history.append(loss)

        return coefficients, float(intercept), loss_history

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
