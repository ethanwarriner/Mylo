"""Binary logistic regression using full-batch gradient descent."""

import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError


class LogisticRegression:
    """Learn the probability of the second of two sorted class labels.

    Attributes
    ----------
    coefficients_ : ndarray of shape (n_features,)
        Weight learned for each feature.
    intercept_ : float
        Score when every feature is zero.
    classes_ : ndarray of shape (2,)
        Original labels in the column order used by predict_proba().
    loss_history_ : list of float
        Mean binary cross-entropy after each parameter update.
    n_samples_ : int
        Number of training samples.
    original_X_shape_, original_y_shape_ : tuple
        Feature and target dimensions before validation
    X_shape_, y_shape_ : tuple
        Feature and target dimensions used for training.
    n_features_ : int
        Number of features per sample.
    feature_names_ : tuple or None
        Training column names, when available.
    learning_rate_, epochs_, threshold_ : float, int, float
        Settings used in the most recent successful training run.

    Examples
    --------
    >>> from mylo.classification import LogisticRegression
    >>> model = LogisticRegression()
    >>> model.train([-2, -1, 1, 2], ["cold", "cold", "warm", "warm"])
    >>> model.predict([-1, 1]).tolist()
    ['cold', 'warm']
    >>> model.predict_proba([0]).tolist()
    [[0.5, 0.5]]
    """

    def __init__(self):
        self.coefficients_ = None
        self.intercept_ = None
        self.classes_ = None
        self.n_samples_ = None
        self.original_X_shape_ = self.original_y_shape_ = None
        self.X_shape_ = self.y_shape_ = None
        self.n_features_ = None
        self.feature_names_ = None
        self.loss_history_ = []
        self.learning_rate_ = None
        self.epochs_ = None
        self.threshold_ = None

    def train(self, X, y, *, learning_rate=0.01, epochs=1000, threshold=0.5):
        """Train from scratch, updating the model only after all epochs succeed.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. A flat sequence represents one feature.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            Two distinct numerical, string or boolean labels.
        learning_rate : float, default=0.01
            Positive step size for gradient descent.
        epochs : int, default=1000
            Number of updates using the entire training set.
        threshold : float, default=0.5
            Minimum probability for predicting ``classes_[1]``, from 0 to 1.

        Returns
        -------
        None
            Stores the learned parameters on this model.

        Raises
        ------
        InvalidParameterError
            If a training setting is invalid.
        InvalidShapeError, FeatureMismatchError
            If the samples, targets or column names are incompatible.
        ValueError
            If data are invalid, there are not exactly two classes, or
            training produces non-finite values.
        """
        if (
            not isinstance(epochs, (int, np.integer))
            or isinstance(epochs, (bool, np.timedelta64))
            or epochs < 1
        ):
            raise InvalidParameterError("epochs must be a positive integer.")

        for name, value in (("learning_rate", learning_rate), ("threshold", threshold)):
            if not isinstance(
                value, (int, float, np.integer, np.floating)
            ) or isinstance(value, (bool, np.timedelta64)):
                raise InvalidParameterError(f"{name} must be a real number.")

        try:
            learning_rate = float(learning_rate)
        except OverflowError as exc:
            raise InvalidParameterError("learning_rate is too large.") from exc

        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise InvalidParameterError("learning_rate must be positive and finite.")

        if not 0 <= threshold <= 1:
            raise InvalidParameterError("threshold must be between 0 and 1.")

        epochs = int(epochs)
        feature_names = get_feature_names(X)
        features, labels = validate_X_y(X, y, task="classification")
        original_shapes = np.shape(X), np.shape(y)
        X = features
        classes, y = np.unique(labels, return_inverse=True)

        if len(classes) != 2:
            raise ValueError(
                "LogisticRegression requires exactly two distinct classes. "
                f"Received {len(classes)}."
            )

        n_samples, n_features = X.shape
        coefficients = np.zeros(n_features)
        intercept = 0.0
        loss_history = []

        # Zero weights and intercept give every sample an initial score of zero.
        logits = np.zeros(n_samples)

        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                for _ in range(epochs):
                    errors = self.sigmoid(logits) - y
                    coefficient_gradient = X.T @ errors / n_samples
                    intercept_gradient = errors.mean()

                    coefficients -= learning_rate * coefficient_gradient
                    intercept -= learning_rate * intercept_gradient

                    # Record loss for the updated model, including the final epoch.
                    logits = X @ coefficients + intercept
                    loss = self.cross_entropy_loss(y, logits, from_logits=True)
                    loss_history.append(loss)

        except FloatingPointError as exc:
            raise ValueError(
                "Training produced non-finite values. Scale the features "
                "or reduce the learning rate."
            ) from exc

        self.coefficients_ = coefficients
        self.intercept_ = float(intercept)
        self.classes_ = classes
        self.loss_history_ = loss_history
        self.n_samples_ = n_samples
        self.original_X_shape_, self.original_y_shape_ = original_shapes
        self.X_shape_, self.y_shape_ = X.shape, y.shape
        self.n_features_ = n_features
        self.feature_names_ = feature_names
        self.learning_rate_ = learning_rate
        self.epochs_ = epochs
        self.threshold_ = float(threshold)

    def predict_proba(self, X):
        """Estimate the probability of each class for every sample.

        Parameters
        ----------
        X : array-like
            Samples in training feature order. A flat sequence represents
            one sample if the model learned multiple features.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Probabilities in the same order as ``classes_``.

        Raises
        ------
        NotTrainedError
            If train() has not succeeded.
        InvalidShapeError, FeatureMismatchError
            If the shape or feature names do not match the model.
        ValueError
            If features are invalid or the scores are non-finite.
        """
        _, _, _, probabilities = self._prediction_steps(X)
        return probabilities

    def predict(self, X):
        """Return one original class label per sample as a 1D NumPy array.

        Accepts the same features as predict_proba(). A probability equal
        to the threshold selects the second class.
        """
        probabilities = self.predict_proba(X)
        positive = probabilities[:, 1] >= self.threshold_

        return self.classes_[positive.astype(int)]

    @staticmethod
    def sigmoid(z):
        """Convert scores to probabilities without exponentiating large positives."""
        z = np.asarray(z, dtype=float)

        with np.errstate(under="ignore"):
            return np.exp(-np.logaddexp(0.0, -z))

    @staticmethod
    def cross_entropy_loss(y_true, y_pred, *, from_logits=False):
        """Return mean binary cross-entropy for targets encoded as 0 and 1.

        Supply one positive-class probability per target, or pass raw scores
        with ``from_logits=True`` to avoid rounding confident predictions to 0 or 1.
        A probability of zero for the correct class gives infinite loss.
        """
        y = np.asarray(y_true)
        values = np.asarray(y_pred, dtype=float)

        if y.ndim != 1 or y.size == 0 or y.shape != values.shape:
            raise ValueError("Expected two nonempty vectors of equal length.")

        if not ((y == 0) | (y == 1)).all():
            raise ValueError("Binary targets must be encoded as 0 or 1.")

        if not np.isfinite(values).all():
            raise ValueError("Predicted values contain non-finite numbers.")

        if from_logits:
            # For a positive target, the loss is log(1 + exp(-score)).
            with np.errstate(under="ignore"):
                losses = np.logaddexp(0.0, np.where(y == 1, -values, values))
        else:
            if np.any((values < 0) | (values > 1)):
                raise ValueError("Probabilities must be between 0 and 1.")

            with np.errstate(divide="ignore"):
                losses = np.where(y == 1, -np.log(values), -np.log1p(-values))

        return float(losses.mean())

    def summary(self):
        """Print training settings, class order, learned weights and loss."""
        self._check_trained()

        print("Logistic Regression - Summary")
        print("-" * 51)
        print(f"    Training samples      {self.n_samples_}")
        print(f"    Input features        {self.n_features_}")
        print(f"    Classes (0, 1)        {self.classes_.tolist()}")
        print(f"    Learning rate         {self.learning_rate_}")
        print(f"    Epochs                {self.epochs_}")
        print(f"    Decision threshold    {self.threshold_}")

        print("\nLearned Parameters")

        for i, weight in enumerate(self.coefficients_):
            name = self.feature_names_[i] if self.feature_names_ else f"x{i + 1}"
            print(f"    {name}    {weight:.6g}")

        print(f"    Intercept    {self.intercept_:.6g}")

        print("\nTraining Loss (binary cross-entropy)")
        print(f"    After epoch 1    {self.loss_history_[0]:.6g}")
        print(f"    Final loss       {self.loss_history_[-1]:.6g}")

    def show_shapes(self, X=None, *, show_math=False):
        """Print training and prediction dimensions without making predictions.

        Parameters
        ----------
        X : array-like or None, default=None
            Optional prediction samples. If omitted, use the training shape.
        show_math : bool, default=False
            Include the dimensions of intermediate calculations.
        """
        self._check_trained()

        if not isinstance(show_math, (bool, np.bool_)):
            raise InvalidParameterError("show_math must be True or False.")

        def describe(original, validated):
            if original == validated:
                return f"{validated} (unchanged)"
            return f"{original} → {validated}"

        shape = self.X_shape_

        if X is not None:
            shape = validate_X(
                X, n_features=self.n_features_, feature_names=self.feature_names_
            ).shape

        n, d = self.X_shape_
        m = shape[0]

        print("Logistic Regression - Shapes")
        print("-" * 51)
        print("Training Data")
        print(f"    Features (X)    {describe(self.original_X_shape_, self.X_shape_)}")
        print(f"    Targets (y)     {describe(self.original_y_shape_, self.y_shape_)}")
        print(f"    Coefficients    {self.coefficients_.shape}")
        print("    Intercept       () (scalar)")

        if show_math:
            print("\nTraining Math")
            print(f"    Errors                  {(n,)}")
            print(f"    Coefficient gradient    {(d, n)} @ {(n,)} → {(d,)}")
            print("    Intercept gradient      () (scalar)")

        if X is None:
            print("\nPrediction Data (using training dimensions)")
        else:
            print("\nPrediction Data")
            print(f"    Features (X)    {describe(np.shape(X), shape)}")

        if show_math:
            print(f"    Logits          {shape} @ {(d,)} + scalar → {(m,)}")
            print(f"    Sigmoid         {(m,)} (one probability per sample)")

        print(f"    Probabilities   {(m, 2)} (one column per class)")
        print(f"    Predictions     {(m,)} (one label per sample)")

    def explain(self, X, *, sample_index=0):
        """Print how one sample becomes a predicted class.

        Parameters
        ----------
        X : array-like
            Samples in the same format as predict().
        sample_index : int, default=0
            Zero-based row position, including for pandas inputs.

        Notes
        -----
        Displayed feature contributions are rounded. The threshold comparison
        uses the full probability. Equality selects the second class.
        """
        features, scores, logits, probabilities = self._prediction_steps(X)

        if (
            not isinstance(sample_index, (int, np.integer))
            or isinstance(sample_index, (bool, np.timedelta64))
            or not 0 <= sample_index < len(features)
        ):
            raise InvalidParameterError(
                f"sample_index must be an integer from 0 to {len(features) - 1}."
            )

        row = features[sample_index]
        z = float(logits[sample_index])
        p0, p1 = probabilities[sample_index].tolist()

        first, second = self.classes_.tolist()
        positive = p1 >= self.threshold_
        comparison = ">=" if positive else "<"

        # Rounding must never make a threshold decision look wrong.
        probability = f"{p1:.6g}"

        if (float(probability) >= self.threshold_) != positive:
            probability = str(p1)

        print("Logistic Regression - Step-by-Step Prediction")
        print("-" * 51)
        print(f"Sample {sample_index}    {row.tolist()}")

        print("\nStep 1 - Multiply each feature by its weight")

        for i, value in enumerate(row):
            name = self.feature_names_[i] if self.feature_names_ else f"x{i + 1}"
            weight = self.coefficients_[i]
            print(f"    {name}    {value:.6g} × {weight:.6g} = {value * weight:.6g}")

        print("\nStep 2 - Add the intercept")

        total = scores[sample_index]
        print(f"    Logit = {total:.6g} + ({self.intercept_:.6g}) = {z:.6g}")

        print("\nStep 3 - Convert the logit to class probabilities")
        print(f"    sigmoid({z:.6g}) = 1 / (1 + exp({-z:.6g})) = {probability}")
        print(f"    P({first}) = {p0:.6g}")
        print(f"    P({second}) = {probability}")

        print("\nStep 4 - Apply the decision threshold")
        print(f"    P({second}) = {probability} {comparison} {self.threshold_}")
        print(f"    Choose {second} at or above the threshold, otherwise {first}.")
        print(f"    Final prediction    {second if positive else first}")

    def _check_trained(self):
        """Require successful training before prediction or inspection."""
        if self.coefficients_ is None:
            raise NotTrainedError("Call train() before using this method.")

    def _prediction_steps(self, X):
        """Use the same batch calculations for prediction and explanation."""
        self._check_trained()

        X = validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

        with np.errstate(over="ignore", invalid="ignore"):
            scores = X @ self.coefficients_
            logits = scores + self.intercept_

        if not np.isfinite(logits).all():
            raise ValueError(
                "Prediction produced non-finite scores. Check feature scales."
            )

        probabilities = np.column_stack((self.sigmoid(-logits), self.sigmoid(logits)))

        return X, scores, logits, probabilities
