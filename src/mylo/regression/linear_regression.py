import textwrap

import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError
from mylo.metrics import mean_squared_error


class LinearRegression:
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
