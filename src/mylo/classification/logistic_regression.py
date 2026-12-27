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
        X, labels = validate_X_y(X, y, task="classification")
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
        if self.coefficients_ is None:
            raise NotTrainedError("Call train() before making predictions.")

        X = validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

        with np.errstate(over="ignore", invalid="ignore"):
            logits = X @ self.coefficients_ + self.intercept_

        if not np.isfinite(logits).all():
            raise ValueError(
                "Prediction produced non-finite scores. Check feature scales."
            )

        # Evaluate both tails directly so a tiny probability survives rounding.
        return np.column_stack((self.sigmoid(-logits), self.sigmoid(logits)))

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
