import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError


class LinearRegression:
    r"""
    Linear regression using ordinary least squares or gradient descent.

    Linear regression models the relationship between one or more
    input features and a continuous numerical target.

    The model learns a coefficient for each feature and an intercept
    by minimizing the squared differences between actual and
    predicted target values.

    Attributes
    ----------
    coefficients_ : ndarray of shape (n_features,) or None
        Learned coefficient associated with each input feature.
        Each coefficient represents the change in the prediction
        for a one-unit increase in its corresponding feature,
        holding all other features constant.

    intercept_ : float or None
        Constant term added to each prediction. Represents the
        predicted target value when all input features are zero.

    n_samples_ : int or None
        Number of samples used during training.

    n_features_ : int or None
        Number of input features observed during training.

    feature_names_ : tuple or None
        Feature names recorded during training, when available.

    original_X_shape_ : tuple or None
        Shape of the training features before validation.

    original_y_shape_ : tuple or None
        Shape of the training targets before validation.

    X_shape_ : tuple or None
        Shape of the feature matrix after validation and reshaping.

    y_shape_ : tuple or None
        Shape of the target vector after validation and reshaping.

    solver_ : str or None
        Optimization algorithm used during the most recent
        successful training run.

    learning_rate_ : float or None
        Learning rate used during gradient descent.
        None when using ordinary least squares.

    epochs_ : int or None
        Number of training epochs performed during gradient descent.
        None when using ordinary least squares.

    loss_history_ : list of float
        Mean squared error recorded after each gradient descent
        update. The first element corresponds to epoch 1.

        Empty before training and when using ordinary least squares.

    Notes
    -----
    The linear regression prediction function is

    .. math::

        \hat{y} = w_1x_1 + w_2x_2 + \cdots + w_dx_d + b

    where :math:`w_j` is the coefficient associated with feature
    :math:`x_j`, :math:`d` is the number of features and :math:`b`
    is the intercept.

    In matrix form,

    .. math::

        \hat{\mathbf{y}} = X\mathbf{w} + b\mathbf{1}

    Learned attributes are populated after a successful call to
    ``train()``. Retraining replaces the previously learned
    parameters, training configuration and loss history.

    Examples
    --------
    Train a simple linear regression model.

    >>> from mylo.regression import LinearRegression
    >>> model = LinearRegression()
    >>> model.train([1, 2, 3, 4], [3, 5, 7, 9])

    Inspect the learned parameters.

    >>> model.coefficients_.round(4)
    array([2.])
    >>> round(model.intercept_, 4)
    1.0

    Make predictions for new samples.

    >>> model.predict([5, 6]).round(4)
    array([11., 13.])
    """

    def __init__(self):
        # Learned parameters
        self.coefficients_ = None
        self.intercept_ = None

        # Training data
        self.n_samples_ = None
        self.n_features_ = None
        self.feature_names_ = None

        # Input shapes
        self.original_X_shape_ = None
        self.original_y_shape_ = None
        self.X_shape_ = None
        self.y_shape_ = None

        # Training configuration
        self.solver_ = None
        self.learning_rate_ = None
        self.epochs_ = None

        # Training history
        self.loss_history_ = []

    def train(
        self,
        X,
        y,
        *,
        solver="least_squares",
        learning_rate=0.01,
        epochs=1000,
        show_progress=False,
        progress_interval=10,
    ):
        r"""
        Learn the coefficients and intercept from training data.

        Supports ordinary least squares and full-batch gradient
        descent for estimating the model parameters.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. Accepts Python lists, NumPy arrays
            and pandas DataFrames or Series.

            Each row represents a sample and each column represents
            a feature. One-dimensional inputs are automatically
            reshaped according to the number of target values.

        y : array-like of shape (n_samples,) or (n_samples, 1)
            Continuous numerical target values corresponding to
            the training samples.

            A single-column target matrix is automatically
            converted into a one-dimensional vector.

        solver : {"least_squares", "gradient_descent"}, default="least_squares"
            Algorithm used to estimate the model parameters.

            - ``"least_squares"`` computes the solution directly
              using NumPy's least-squares solver.
            - ``"gradient_descent"`` iteratively updates the
              coefficients and intercept to minimize the mean
              squared error.

        learning_rate : float, default=0.01
            Step size used when updating the coefficients and
            intercept during gradient descent.

            Must be a positive, finite number. Excessively large
            values may cause training to diverge.

            Only used when ``solver="gradient_descent"``.

        epochs : int, default=1000
            Number of complete passes through the training dataset.
            Each epoch performs one parameter update using all
            training samples.

            Must be a positive integer.

            Only used when ``solver="gradient_descent"``.

        show_progress : bool, default=False
            Display training progress, including the current epoch
            and mean squared error.

            Only used when ``solver="gradient_descent"``.

        progress_interval : int, default=10
            Number of epochs between displayed progress updates.

            The first and final epochs are always displayed when
            progress reporting is enabled.

            Must be a positive integer. This setting does not
            affect how frequently training losses are recorded.

            Only used when ``solver="gradient_descent"``.

        Returns
        -------
        None
            Updates the model's learned attributes in place.

        Raises
        ------
        InvalidParameterError
            If the solver is unsupported or a gradient descent
            parameter is invalid.

        InvalidShapeError
            If the inputs are empty, have invalid dimensions,
            contain different numbers of samples or have
            incompatible pandas indexes.

        FeatureMismatchError
            If the training DataFrame contains duplicate
            feature names.

        ValueError
            If the inputs contain non-finite values or cannot
            be converted to real numbers.

        FloatingPointError
            If gradient descent produces non-finite predictions
            or loss values during training.

        Notes
        -----
        Ordinary least squares minimizes the residual sum of squares.

        .. math::

            \mathrm{RSS} =
            \sum_{i=1}^{n}(y_i-\hat{y}_i)^2

        Gradient descent minimizes the mean squared error.

        .. math::

            J(\mathbf{w}, b) =
            \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2

        Both objectives have the same set of minimizing parameters.

        Gradient descent initializes all coefficients and the
        intercept to zero. After each parameter update, the mean
        squared error is recorded in ``loss_history_``.

        Training losses are recorded regardless of whether
        ``show_progress`` is enabled.

        Each successful training call replaces the previously
        learned parameters, training configuration and loss
        history. If training fails, the previous model state
        is preserved.

        Examples
        --------
        Train using ordinary least squares.

        >>> from mylo.regression import LinearRegression
        >>> X = [1, 2, 3, 4]
        >>> y = [3, 5, 7, 9]
        >>> model = LinearRegression()
        >>> model.train(X, y)
        >>> model.predict([5, 6]).round(4)
        array([11., 13.])

        Train using gradient descent.

        >>> model.train(
        ...     X,
        ...     y,
        ...     solver="gradient_descent",
        ...     learning_rate=0.01,
        ...     epochs=5000,
        ... )

        Inspect the number of recorded training losses.

        >>> len(model.loss_history_)
        5000

        Check whether the training loss decreased.

        >>> model.loss_history_[-1] < model.loss_history_[0]
        True
        """
        # Validate solver
        if not isinstance(solver, str) or solver not in [
            "least_squares",
            "gradient_descent",
        ]:
            raise InvalidParameterError(
                f"Expected solver='least_squares' or solver='gradient_descent', received {solver!r}."
            )

        # Validate training data and record original input shapes
        feature_names = get_feature_names(X)
        features, targets = validate_X_y(X, y, task="regression")
        original_X_shape = np.shape(X)
        original_y_shape = np.shape(y)

        if solver == "least_squares":
            # The final column of ones lets us learn the intercept.
            X_augmented = np.column_stack((features, np.ones(len(features))))
            parameters = np.linalg.lstsq(X_augmented, targets, rcond=None)[0]

            coefficients = parameters[:-1]
            intercept = float(parameters[-1])

            loss_history = []
            learning_rate = None
            epochs = None
        else:
            coefficients, intercept, loss_history = self._gradient_descent(
                features,
                targets,
                learning_rate=learning_rate,
                epochs=epochs,
                show_progress=show_progress,
                progress_interval=progress_interval,
            )

        # Learned parameters
        self.coefficients_ = coefficients
        self.intercept_ = intercept

        # Training data
        self.n_samples_, self.n_features_ = features.shape
        self.feature_names_ = feature_names

        # Input shapes
        self.original_X_shape_ = original_X_shape
        self.original_y_shape_ = original_y_shape
        self.X_shape_ = features.shape
        self.y_shape_ = targets.shape

        # Training configuration
        self.solver_ = solver
        self.learning_rate_ = learning_rate
        self.epochs_ = epochs

        # Training history
        self.loss_history_ = loss_history

    def predict(self, X):
        r"""
        Predict one target value per sample..

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Supply features in training order. If both inputs have column
            names, the names and order must match.

            A flat list such as ``[2, 5]`` represents two samples for a
            one-feature model or one sample for a two-feature model.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predictions in the original sample order.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.
        FeatureMismatchError
            If the feature count, names, or order differ from training.
        InvalidShapeError
            If the input is empty or has invalid dimensions.
        ValueError
            If the input cannot be converted to finite numbers.

        Notes
        -----
        Multiply each feature by its coefficient, sum the results, and
        add the intercept.

        .. math::

            \hat{y} = \mathbf{x}^{\mathsf{T}}\mathbf{w} + b

        Examples
        --------
        >>> from mylo.regression import LinearRegression
        >>> model = LinearRegression()
        >>> model.train([1, 2, 3], [3, 5, 7])
        >>> model.predict([4, 5]).round(4)
        array([ 9., 11.])
        """
        self._check_trained("predict")

        features = validate_X(
            X,
            n_features=self.n_features_,
            feature_names=self.feature_names_,
        )

        return features @ self.coefficients_ + self.intercept_

    def summary(self):
        """
        Print the training configuration, learned parameters, and regression equation.

        For gradient descent, also show the learning rate, number of epochs,
        and final training MSE.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.
        """
        self._check_trained("summary")

        solver_name = self.solver_.replace("_", " ").title()
        feature_names = self._get_feature_labels()
        width = max(24, max(len(name) for name in feature_names) + 2)
        divider = "-" * 51

        print("Linear Regression - Summary")
        print(divider)
        print("\nModel Information")
        print(f"    {'Solver':<{width}}{solver_name}")
        print(f"    {'Training samples':<{width}}{self.n_samples_}")
        print(f"    {'Input features':<{width}}{self.n_features_}")

        print("\nLearned Parameters")
        print(divider)
        print(f"    {'Intercept':<{width}}{self.intercept_:.4f}")

        for name, coefficient in zip(feature_names, self.coefficients_, strict=True):
            print(f"    {name:<{width}}{coefficient:.4f}")

        print("\nRegression Equation")
        print(f"    y = {self._format_equation(feature_names)}")

        if self.solver_ == "gradient_descent":
            print("\nTraining Information")
            print(f"    {'Learning rate':<{width}}{self.learning_rate_}")
            print(f"    {'Epochs':<{width}}{self.epochs_}")
            print(f"    {'Final MSE':<{width}}{self.loss_history_[-1]:.4e}")

    def show_shapes(self, X=None, *, show_math=False):
        """
        Show how Mylo reshapes training data and optional prediction inputs.

        Parameters
        ----------
        X : array-like or None, default=None
            New samples to inspect without calling ``predict()``.

        show_math : bool, default=False
            Show the dimensions in the prediction equation. If X is
            omitted, use the training dimensions.

        Notes
        -----
        With n samples and d features, each row produces one prediction.

        ``(n, d) @ (d,) + scalar → (n,)``
        """
        self._check_trained("show_shapes")

        if not isinstance(show_math, (bool, np.bool_)):
            raise InvalidParameterError("show_math must be True or False.")

        # Determine which feature matrix to use for prediction shapes
        matrix_shape = self.X_shape_

        if X is not None:
            features = validate_X(
                X,
                n_features=self.n_features_,
                feature_names=self.feature_names_,
            )
            matrix_shape = features.shape

        prediction_shape = (matrix_shape[0],)

        # Describe dimensions in plain English
        def describe_shape(shape):
            rows, columns = shape
            samples = "sample" if rows == 1 else "samples"
            features = "feature" if columns == 1 else "features"
            return f"{rows} {samples} with {columns} {features} per sample"

        # Display any automatic shape transformations
        def print_shape(label, original, current):
            change = "(unchanged)" if original == current else f"→ {current}"
            print(f"    {label:<20}{original} {change}")

        # Training data
        print("Linear Regression - Shapes")
        print("-" * 51)
        print("\nTraining Data\n")
        print(f"    {describe_shape(self.X_shape_)}\n")
        print_shape("Features (X)", self.original_X_shape_, self.X_shape_)
        print_shape("Targets (y)", self.original_y_shape_, self.y_shape_)

        # Prediction data
        if X is not None:
            print("\nPrediction Data\n")
            print(f"    {describe_shape(matrix_shape)}\n")
            print_shape("Features (X)", np.shape(X), matrix_shape)
            print(f"    {'Predictions':<20}{prediction_shape} (one per sample)")

        # Prediction mathematics
        if show_math:
            source = "training data" if X is None else "prediction data"
            print(f"\nPrediction Math ({source})\n")
            print("    predictions = X @ coefficients + intercept")
            print(
                f"    {matrix_shape} @ {self.coefficients_.shape} + scalar → {prediction_shape}"
            )
            print("\n    @ represents matrix multiplication.")

    def explain(self, X, *, sample_index=0):
        r"""
        Show how each feature contributes to one prediction.

        Parameters
        ----------
        X : array-like
            Samples with features in training order.
        sample_index : int, default=0
            Row position starting at zero, even for a pandas input.

        Notes
        -----
        Multiply each feature by its coefficient, then add the intercept
        to the sum of those contributions.

        .. math::

            c_j = w_j x_j, \qquad \hat{y} = \sum_{j=1}^{d} c_j + b

        Only the displayed values are rounded.
        """
        self._check_trained("explain")

        features = validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

        # Validate sample index
        if (
            isinstance(sample_index, (bool, np.bool_, np.timedelta64))
            or not isinstance(sample_index, (int, np.integer))
            or not 0 <= sample_index < len(features)
        ):
            raise InvalidParameterError(
                f"sample_index must be an integer from 0 to {len(features) - 1}."
            )

        # Calculate individual contributions and final prediction
        sample = features[sample_index]
        contributions = sample * self.coefficients_
        prediction = float(np.sum(contributions) + self.intercept_)

        # Prepare feature names and values for display
        names = self._get_feature_labels()
        values = [f"{value:z.4f}" for value in sample]
        width = max(8, max(len(name) for name in names) + 2)

        print("Linear Regression - Step-by-Step Prediction")
        print("-" * 43)
        print(f"\nSample {sample_index}\n")

        for name, value in zip(names, values, strict=True):
            print(f"    {name:<{width}}{value}")

        print("\nStep 1 - Regression Equation\n")
        print(f"    y = {self._format_equation(names)}")

        print("\nStep 2 - Substitute Feature Values\n")
        print(f"    y = {self._format_equation(values)}")

        print("\nStep 3 - Calculate Feature Contributions\n")

        # Align contribution table columns
        def table_row(name, value, coefficient, contribution):
            return f"{name:<{width + 4}}{value:>11}{coefficient:>22}{contribution:>23}"

        header = table_row("Feature", "Value", "Coefficient", "Contribution")
        divider = "-" * len(header)

        print("    " + header)
        print("    " + divider)

        for i, name in enumerate(names):
            coefficient = f"{self.coefficients_[i]:z.4f}"
            contribution = f"{contributions[i]:+z.4f}"
            print("    " + table_row(name, values[i], coefficient, contribution))

        print("    " + table_row("Intercept", "", "", f"{self.intercept_:+z.4f}"))

        print("\nStep 4 - Sum Contributions\n")

        expression = f"{contributions[0]:z.4f}"

        for term in [*contributions[1:], self.intercept_]:
            sign = "-" if term < 0 else "+"
            expression += f" {sign} {abs(term):.4f}"

        print(f"    y = {expression}\n")
        print(divider)
        print(f"Final Prediction    {prediction:z.4f}")

    def _gradient_descent(
        self, X, y, *, learning_rate, epochs, show_progress, progress_interval
    ):
        """Optimize coefficients and intercept using full-batch gradient descent."""
        # Validate positive integer parameters
        for name, value in (
            ("epochs", epochs),
            ("progress_interval", progress_interval),
        ):
            if (
                isinstance(value, (bool, np.timedelta64))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise InvalidParameterError(f"{name} must be a positive integer.")

        # Validate progress reporting
        if not isinstance(show_progress, (bool, np.bool_)):
            raise InvalidParameterError("show_progress must be True or False.")

        # Validate learning rate
        learning_rate_error_msg = "learning_rate must be a positive, finite number."
        if isinstance(learning_rate, (bool, np.timedelta64)) or not isinstance(
            learning_rate, (int, float, np.integer, np.floating)
        ):
            raise InvalidParameterError(learning_rate_error_msg)

        try:
            learning_rate = float(learning_rate)
        except OverflowError as exc:
            raise InvalidParameterError(learning_rate_error_msg) from exc

        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise InvalidParameterError(learning_rate_error_msg)

        # Initialize parameters
        n_samples, n_features = X.shape

        coefficients = np.zeros(n_features)
        intercept = 0.0
        loss_history = []

        # Initial predictions are zero because all parameters start at zero
        errors = -y

        if show_progress:
            print("Linear Regression - Training")
            print("------------------------------------------------------------")
            print()
            print("Solver              Gradient Descent")
            print(f"Learning rate       {learning_rate}")
            print(f"Epochs              {epochs}")
            print()
            print("Epoch              MSE")
            print("--------------------------------")

        with np.errstate(over="ignore", invalid="ignore"):
            for epoch in range(1, int(epochs) + 1):
                # Calculate gradients
                coefficient_gradient = (2 / n_samples) * (X.T @ errors)
                intercept_gradient = (2 / n_samples) * np.sum(errors)

                # Update parameters
                coefficients -= learning_rate * coefficient_gradient
                intercept -= learning_rate * intercept_gradient

                # Calculate updated predictions
                predictions = X @ coefficients + intercept

                if not np.isfinite(predictions).all():
                    raise FloatingPointError(
                        f"Non-finite predictions at epoch {epoch}. "
                        "Reduce learning_rate or scale your features."
                    )

                # Calculate errors and mean squared error
                errors = predictions - y
                loss = float(np.mean(errors**2))

                if not np.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at epoch {epoch}. "
                        "Reduce learning_rate or scale your features."
                    )

                loss_history.append(loss)

                if show_progress and (
                    epoch == 1 or epoch % progress_interval == 0 or epoch == epochs
                ):
                    progress = f"{epoch}/{epochs}"
                    print(f"{progress:<19}{loss:.6f}")

        if show_progress:
            print("\nTraining complete.")

        return coefficients, float(intercept), loss_history

    def _check_trained(self, method_name):
        if self.coefficients_ is None or self.intercept_ is None:
            raise NotTrainedError(
                f"The model must be trained before calling {method_name}(). "
                "Call train() first."
            )

    def _get_feature_labels(self):
        if self.feature_names_ is None:
            return [f"x{i + 1}" for i in range(self.n_features_)]

        return [str(name) for name in self.feature_names_]

    def _format_equation(self, labels):
        """Build the equation using feature names or substituted values."""
        equation = ""

        for label, weight in zip(labels, self.coefficients_, strict=True):
            if equation:
                equation += " - " if weight < 0 else " + "
            elif weight < 0:
                equation += "-"

            equation += f"{abs(weight):.4f}({label})"

        sign = "-" if self.intercept_ < 0 else "+"
        return f"{equation} {sign} {abs(self.intercept_):.4f}"
