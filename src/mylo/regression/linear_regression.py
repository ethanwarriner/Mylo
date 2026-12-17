import textwrap

import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError
from mylo.metrics import mean_squared_error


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

        # Preserve feature names before NumPy conversion
        feature_names = get_feature_names(X)

        # Preserve original inputs
        original_X, original_y = X, y

        # Validate training data
        X, y = validate_X_y(X, y, task="regression")

        # Determine original input shapes
        original_X_shape = np.shape(original_X)
        original_y_shape = np.shape(original_y)

        if solver == "least_squares":
            coefficients, intercept = self._least_squares(X, y)
            loss_history = []
            learning_rate = None
            epochs = None
        else:
            coefficients, intercept, loss_history = self._gradient_descent(
                X,
                y,
                learning_rate=learning_rate,
                epochs=epochs,
                show_progress=show_progress,
                progress_interval=progress_interval,
            )

        # Store learned parameters
        self.n_features_ = X.shape[1]
        self.feature_names_ = feature_names
        self.coefficients_ = coefficients
        self.intercept_ = intercept
        self.loss_history_ = loss_history
        self.solver_ = solver
        self.n_samples_ = X.shape[0]
        self.learning_rate_ = learning_rate
        self.epochs_ = epochs
        self.original_X_shape_ = original_X_shape
        self.original_y_shape_ = original_y_shape
        self.X_shape_ = X.shape
        self.y_shape_ = y.shape

    def predict(self, X):
        r"""
        Predict continuous target values for new samples.

        Predictions are calculated using the coefficients and
        intercept learned during training.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Input features. Accepts Python lists, NumPy arrays
            and pandas DataFrames or Series.

            Each sample must contain the same number of features
            used during training, in the same order.

            One-dimensional inputs are automatically reshaped
            according to the number of features learned during
            training.

            - For a single-feature model, each value represents
              a separate sample.
            - For a multiple-feature model, the entire input
              represents a single sample.

            When both training and prediction inputs contain
            feature names, their names and order must match.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted target values in the same order as the
            supplied samples.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.

        FeatureMismatchError
            If the number of features, feature names or feature
            ordering is incompatible with the training data.

        InvalidShapeError
            If the input is empty or has invalid dimensions.

        ValueError
            If the input contains non-finite values or cannot
            be converted to real numbers.

        Notes
        -----
        Predictions are calculated using

        .. math::

            \hat{\mathbf{y}} = X\mathbf{w} + b\mathbf{1}

        where

        - :math:`X` is the input feature matrix.
        - :math:`\mathbf{w}` is the learned coefficient vector.
        - :math:`b` is the learned intercept.
        - :math:`\mathbf{1}` is a vector of ones.
        - :math:`\hat{\mathbf{y}}` is the prediction vector.

        Each feature value is multiplied by its corresponding
        coefficient. The resulting contributions are summed
        and the intercept is added.

        The equivalent NumPy expression is

        .. code-block:: python

            predictions = X @ self.coefficients_ + self.intercept_

        Examples
        --------
        Predict multiple samples using a single feature.

        >>> from mylo.regression import LinearRegression
        >>> model = LinearRegression()
        >>> model.train([1, 2, 3, 4], [3, 5, 7, 9])
        >>> model.predict([5, 6, 7]).round(4)
        array([11., 13., 15.])

        Predict a single sample using multiple features.

        >>> X = [[0, 0], [1, 0], [0, 1], [1, 1]]
        >>> y = [5, 7, 2, 4]
        >>> model.train(X, y)
        >>> model.predict([1, 3]).round(4)
        array([-2.])

        Predict multiple samples using multiple features.

        >>> model.predict([[1, 3], [4, 0]]).round(4)
        array([-2., 13.])
        """
        # Ensure the model has been trained
        self._check_trained("predict")

        # Validate prediction data
        X = validate_X(
            X,
            n_features=self.n_features_,
            feature_names=self.feature_names_,
        )

        return X @ self.coefficients_ + self.intercept_

    def summary(self):
        """
        Display a summary of the trained linear regression model.

        The summary includes the training configuration, learned
        parameters and regression equation.

        Returns
        -------
        None
            Prints the model summary to standard output.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.

        Notes
        -----
        The summary displays the following information.

        - Solver used during training.
        - Number of training samples.
        - Number of input features.
        - Learned coefficients and intercept.
        - Learned regression equation.

        When gradient descent is used, the summary also displays
        the learning rate, number of epochs and final training
        mean squared error.

        Feature names are displayed when available. Otherwise,
        generic labels such as ``x1``, ``x2`` and ``x3`` are used.

        Displayed numerical values are rounded for readability.
        The underlying model parameters retain their full precision.

        Calling this method does not modify the trained model.

        Examples
        --------
        Train a model and display its summary.

        >>> from mylo.regression import LinearRegression
        >>> model = LinearRegression()
        >>> model.train([1, 2, 3, 4], [3, 5, 7, 9])
        >>> model.summary()  # doctest: +ELLIPSIS
        Linear Regression - Summary...
        """
        # Ensure the model has been trained
        self._check_trained("summary")

        solver_name = self.solver_.replace("_", " ").title()

        # Determine feature names
        feature_names = self._get_feature_labels()

        # Accommodate longer feature names
        width = max(24, max(len(name) for name in feature_names) + 2)

        # Model information
        output = textwrap.dedent(f"""\
            Linear Regression - Summary
            ---------------------------------------------------

            Model Information
                {"Solver":<{width}}{solver_name}
                {"Training samples":<{width}}{self.n_samples_}
                {"Input features":<{width}}{self.n_features_}

            Learned Parameters
            ---------------------------------------------------
                {"Intercept":<{width}}{self.intercept_:.4f}
        """)

        # Learned coefficients
        for name, coefficient in zip(feature_names, self.coefficients_, strict=True):
            output += f"    {name:<{width}}{coefficient:.4f}\n"

        # Regression equation
        output += "\nRegression Equation\n"
        output += f"    y = {self._format_equation(feature_names)}\n"

        # Gradient descent information
        if self.solver_ == "gradient_descent":
            output += textwrap.dedent(f"""
                Training Information
                    {"Learning rate":<{width}}{self.learning_rate_}
                    {"Epochs":<{width}}{self.epochs_}
                    {"Final MSE":<{width}}{self.loss_history_[-1]:.4e}
            """)

        print(output, end="")

    def show_shapes(self, X=None, *, show_math=False):
        r"""
        Display the dimensions of training and prediction data.

        Shows how Mylo interprets input data by comparing the
        original input shapes with their internally validated
        and reshaped representations.

        Parameters
        ----------
        X : array-like or None, default=None
            Optional input features used to demonstrate prediction
            shapes.

            If provided, the original and internally converted
            feature shapes are displayed alongside the expected
            shape of the prediction vector.

            If None, only training data shapes are displayed.

        show_math : bool, default=False
            Display the mathematical expression used to calculate
            predictions, including the dimensions of the feature
            matrix, coefficient vector and resulting predictions.

            Uses the supplied prediction data when available.
            Otherwise, uses the training data dimensions.

        Returns
        -------
        None
            Prints the shape information to standard output.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.

        InvalidParameterError
            If ``show_math`` is not a boolean.

        FeatureMismatchError
            If the supplied features are incompatible with the
            features used during training.

        InvalidShapeError
            If the supplied input is empty or has invalid
            dimensions.

        ValueError
            If the supplied input contains non-finite values
            or cannot be converted to real numbers.

        Notes
        -----
        Mylo represents input features as a two-dimensional
        matrix of shape ``(n_samples, n_features)`` and regression
        targets as a one-dimensional vector of shape ``(n_samples,)``.

        During prediction, the dimensions of the matrix
        multiplication follow

        .. math::

            \underbrace{X}_{n \times d}
            \underbrace{\mathbf{w}}_{d}
            + \underbrace{b}_{\text{scalar}}
            \longrightarrow
            \underbrace{\hat{\mathbf{y}}}_{n}

        where :math:`n` is the number of samples and :math:`d`
        is the number of features. The scalar intercept is added
        to every element of the resulting vector.

        This method can be called immediately after training.
        A previous call to ``predict()`` is not required.

        Calling this method does not modify the trained model.

        Examples
        --------
        Inspect the training data shapes.

        >>> from mylo.regression import LinearRegression
        >>> model = LinearRegression()
        >>> model.train([1, 2, 3, 4], [3, 5, 7, 9])
        >>> model.show_shapes()  # doctest: +ELLIPSIS
        Linear Regression - Shapes...

        Inspect training and prediction data shapes.

        >>> model.show_shapes([5, 6, 7])  # doctest: +ELLIPSIS
        Linear Regression - Shapes...

        Include the dimensions of the prediction calculation.

        >>> model.show_shapes([5, 6, 7], show_math=True)  # doctest: +ELLIPSIS
        Linear Regression - Shapes...
        """
        # Ensure the model has been trained
        self._check_trained("show_shapes")

        if not isinstance(show_math, (bool, np.bool_)):
            raise InvalidParameterError("show_math must be True or False.")

        # Convert dimensions into plain English
        def describe_shape(shape):
            rows, columns = shape

            samples = "sample" if rows == 1 else "samples"
            features = "feature" if columns == 1 else "features"

            return f"{rows} {samples} with {columns} {features} per sample"

        # Display shape transformations
        def format_shape(original, converted):
            if original == converted:
                return f"{original} (unchanged)"

            return f"{original} → {converted}"

        # Training data
        X_shape = format_shape(self.original_X_shape_, self.X_shape_)
        y_shape = format_shape(self.original_y_shape_, self.y_shape_)

        output = textwrap.dedent(f"""\
            Linear Regression - Shapes
            ---------------------------------------------------

            Training Data

                {describe_shape(self.X_shape_)}

                {"Features (X)":<20}{X_shape}
                {"Targets (y)":<20}{y_shape}
        """)

        feature_matrix_shape = self.X_shape_
        data_name = "training data"

        # Prediction data
        if X is not None:
            features = validate_X(
                X,
                n_features=self.n_features_,
                feature_names=self.feature_names_,
            )

            feature_matrix_shape = features.shape
            data_name = "prediction data"

            input_shape = format_shape(np.shape(X), feature_matrix_shape)
            prediction_shape = (feature_matrix_shape[0],)

            output += textwrap.dedent(f"""
                Prediction Data

                    {describe_shape(feature_matrix_shape)}

                    {"Features (X)":<20}{input_shape}
                    {"Predictions":<20}{prediction_shape} (one per sample)
            """)

        # Optional mathematical representation
        if show_math:
            result_shape = (feature_matrix_shape[0],)

            output += textwrap.dedent(f"""
                Prediction Math ({data_name})

                    predictions = X @ coefficients + intercept
                    {feature_matrix_shape} @ {self.coefficients_.shape} + scalar → {result_shape}

                    @ represents matrix multiplication.
            """)

        print(output, end="")

    def explain(self, X, *, sample_index=0):
        r"""
        Explain how the model calculates an individual prediction.

        Displays the learned regression equation, substitutes the
        selected sample's feature values and calculates each
        feature's contribution to the final prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Input features containing the sample to explain.

            The number and ordering of features must match those
            used during training.

        sample_index : int, default=0
            Zero-based position of the sample to explain.

            For example, an index of 0 selects the first sample,
            while an index of 1 selects the second sample.

            When using pandas inputs, samples are selected by
            position regardless of their index labels.

        Returns
        -------
        None
            Prints a step-by-step explanation of the prediction
            to standard output.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.

        InvalidParameterError
            If ``sample_index`` is not an integer or falls
            outside the range of available samples.

        FeatureMismatchError
            If the supplied features are incompatible with the
            features used during training.

        InvalidShapeError
            If the supplied input is empty or has invalid
            dimensions.

        ValueError
            If the supplied input contains non-finite values
            or cannot be converted to real numbers.

        Notes
        -----
        The explanation consists of four steps.

        1. Display the learned regression equation.
        2. Substitute the selected sample's feature values.
        3. Calculate each feature's contribution.
        4. Sum the contributions and add the intercept.

        The contribution of feature :math:`j` is calculated as

        .. math::

            c_j = w_j x_j

        where :math:`w_j` is the learned coefficient and
        :math:`x_j` is the corresponding feature value.

        The final prediction is therefore

        .. math::

            \hat{y} = \sum_{j=1}^{d} c_j + b

        where :math:`d` is the number of features and
        :math:`b` is the intercept.

        A positive contribution increases the prediction relative
        to the intercept, while a negative contribution decreases
        it, holding all other contributions fixed.

        Displayed numerical values are rounded for readability.
        The final prediction is calculated using the original
        parameter values at full precision.

        This method can be called immediately after training.
        A previous call to ``predict()`` is not required.

        Calling this method does not modify the trained model.

        Examples
        --------
        Train a multiple linear regression model.

        >>> from mylo.regression import LinearRegression
        >>> X = [[0, 0], [1, 0], [0, 1], [1, 1]]
        >>> y = [5, 7, 2, 4]
        >>> model = LinearRegression()
        >>> model.train(X, y)

        Explain a single prediction.

        >>> model.explain([1, 3])  # doctest: +ELLIPSIS
        Linear Regression - Step-by-Step Prediction...

        Explain the second sample in a collection of samples.

        >>> X_test = [[1, 3], [4, 0]]
        >>> model.explain(X_test, sample_index=1)  # doctest: +ELLIPSIS
        Linear Regression - Step-by-Step Prediction...
        """
        # Ensure the model has been trained
        self._check_trained("explain")

        # Validate input data
        X = validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

        # Validate sample index
        if (
            isinstance(sample_index, (bool, np.bool_, np.timedelta64))
            or not isinstance(sample_index, (int, np.integer))
            or not 0 <= sample_index < X.shape[0]
        ):
            raise InvalidParameterError(
                f"sample_index must be an integer from 0 to {X.shape[0] - 1}."
            )

        # Determine feature names
        feature_names = self._get_feature_labels()

        # Extract sample
        sample_row = X[sample_index]

        # Calculate contributions and prediction
        contributions = sample_row * self.coefficients_
        prediction = float(np.sum(contributions) + self.intercept_)

        # Prepare values for display
        width = max(8, max(len(name) for name in feature_names) + 2)

        formatted_inputs = "\n".join(
            f"    {name:<{width}}{value:z.4f}"
            for name, value in zip(feature_names, sample_row, strict=True)
        )

        # Step 1 - Regression Equation
        equation = self._format_equation(feature_names)

        # Step 2 - Substitute feature values
        formatted_values = [f"{value:z.4f}" for value in sample_row]
        substitution = self._format_equation(formatted_values)

        # Step 3 - Calculate feature contributions
        def table_row(name, value, coefficient, contribution):
            return f"{name:<{width + 4}}{value:>11}{coefficient:>22}{contribution:>23}"

        header = table_row("Feature", "Value", "Coefficient", "Contribution")
        divider = "-" * len(header)

        rows = [header, divider]

        for i, name in enumerate(feature_names):
            row = table_row(
                name,
                f"{sample_row[i]:z.4f}",
                f"{self.coefficients_[i]:z.4f}",
                f"{contributions[i]:+z.4f}",
            )

            rows.append(row)

        rows.append(table_row("Intercept", "", "", f"{self.intercept_:+z.4f}"))

        table = textwrap.indent("\n".join(rows), "    ")

        # Step 4 - Sum contributions
        sum_expression = f"{contributions[0]:z.4f}"

        for term in [*contributions[1:], self.intercept_]:
            sign = "-" if term < 0 else "+"
            sum_expression += f" {sign} {abs(term):.4f}"

        # Format final output
        output = textwrap.dedent("""\
            Linear Regression - Step-by-Step Prediction
            -------------------------------------------

            Sample {sample_index}

            {formatted_inputs}

            Step 1 - Regression Equation

                y = {equation}
            
            Step 2 - Substitute Feature Values

                y = {substitution}

            Step 3 - Calculate Feature Contributions

            {table}

            Step 4 - Sum Contributions

                y = {sum_expression}

            {divider}
            Final Prediction    {prediction:z.4f}
        """).format(
            sample_index=sample_index,
            formatted_inputs=formatted_inputs,
            equation=equation,
            substitution=substitution,
            table=table,
            sum_expression=sum_expression,
            divider=divider,
            prediction=prediction,
        )

        print(output, end="")

    def _least_squares(self, X, y):
        """Estimate coefficients and intercept using ordinary least squares."""
        X_augmented = np.column_stack((X, np.ones(X.shape[0])))

        parameters = np.linalg.lstsq(X_augmented, y, rcond=None)[0]

        coefficients = parameters[:-1]
        intercept = float(parameters[-1])

        return coefficients, intercept

    def _gradient_descent(
        self, X, y, *, learning_rate, epochs, show_progress, progress_interval
    ):
        """Optimize coefficients and intercept using full-batch gradient descent."""
        # Validate epochs
        if (
            isinstance(epochs, (bool, np.timedelta64))
            or not isinstance(epochs, (int, np.integer))
            or epochs < 1
        ):
            raise InvalidParameterError("epochs must be a positive integer.")

        # Validate show_progress
        if not isinstance(show_progress, (bool, np.bool_)):
            raise InvalidParameterError("show_progress must be True or False.")

        # Validate progress interval
        if (
            isinstance(progress_interval, (bool, np.timedelta64))
            or not isinstance(progress_interval, (int, np.integer))
            or progress_interval < 1
        ):
            raise InvalidParameterError("progress_interval must be a positive integer.")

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

        # Initial predictions
        predictions = X @ coefficients + intercept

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
                # Calculate prediction errors
                errors = predictions - y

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

                # Calculate and validate loss
                loss = mean_squared_error(y, predictions)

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

    def _format_equation(self, feature_names):
        equation = ""

        for i, coefficient in enumerate(self.coefficients_):
            if i == 0:
                sign = "" if coefficient >= 0 else "-"
            else:
                sign = " + " if coefficient >= 0 else " - "

            equation += f"{sign}{np.abs(coefficient):.4f}({feature_names[i]})"

        sign = " + " if self.intercept_ >= 0 else " - "
        equation += f"{sign}{np.abs(self.intercept_):.4f}"

        return equation
