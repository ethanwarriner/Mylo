"""K-nearest neighbours for binary and multiclass classification."""

import textwrap
from collections import Counter

import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError


class KNearestNeighbors:
    r"""Classify a sample using the votes of its k nearest training examples.

    Training stores labelled examples. At prediction time, the model
    measures how far each example is from the query and lets the nearest
    ones vote. Features with larger scales can dominate these distances.

    Notes
    -----
    For a query :math:`q` and a training sample :math:`x`, Euclidean
    distance measures the straight-line distance. Manhattan distance
    adds the absolute differences across features.

    .. math::

        d_E(q,x) = \sqrt{\sum_j (q_j - x_j)^2}
        \qquad
        d_M(q,x) = \sum_j |q_j - x_j|

    Examples
    --------
    The three closest examples to 4 are 5 (Dog), 2 (Cat) and 1 (Cat).

    >>> from mylo.classification import KNearestNeighbors
    >>> X = [1, 2, 5, 10]
    >>> y = ["Cat", "Cat", "Dog", "Dog"]
    >>> model = KNearestNeighbors()
    >>> model.train(X, y, k=3)
    >>> distances, indices = model.kneighbors([4])
    >>> distances.tolist(), indices.tolist()
    ([[1.0, 2.0, 3.0]], [[2, 1, 0]])

    Cat gets two of the three votes. The columns follow the order of
    the labels in ``classes_``.

    >>> model.classes_.tolist()
    ['Cat', 'Dog']
    >>> model.predict_proba([4]).round(3).tolist()
    [[0.667, 0.333]]
    >>> model.predict([4]).tolist()
    ['Cat']

    With inverse-distance voting, the nearest Dog gets a weight of 1.
    The two Cats get weights of 1/2 and 1/3, so Dog wins.

    >>> model.train(X, y, k=3, voting="inverse_distance")
    >>> model.predict([4]).tolist()
    ['Dog']
    """

    def __init__(self):
        self.X_train_ = self.y_train_ = None
        self.classes_ = self.feature_names_ = None
        self.n_samples_ = self.n_features_ = self.n_classes_ = None

        self.original_X_shape_ = self.original_y_shape_ = None
        self.X_shape_ = self.y_shape_ = None

        self.n_neighbors_ = self.metric_ = self.voting_ = None

    def train(self, X, y, *, k=3, metric="euclidean", voting="uniform"):
        """Store copies of the training examples and their class labels.

        Pass ``k``, ``metric`` and ``voting`` by name.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. A flat list with one value per label
            represents a single feature.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            One class label per training sample.
        k : int, default=3
            Number of neighbours to use, from 1 to the training sample count.
        metric : {"euclidean", "manhattan"}, default="euclidean"
            How to measure the distance between samples.
        voting : {"uniform", "inverse_distance"}, default="uniform"
            Give each neighbour one vote or give closer neighbours more
            weight. With inverse-distance voting, if any selected neighbours
            match exactly, only those matches vote and each has equal weight.

        Returns
        -------
        None
            Successful training replaces the previous data and settings.
        """
        features, targets = validate_X_y(X, y, task="classification")

        # Validate hyperparameters
        if (
            not isinstance(k, (int, np.integer))
            or isinstance(k, (bool, np.timedelta64))
            or not 1 <= k <= len(features)
        ):
            raise InvalidParameterError(
                f"k must be an integer between 1 and {len(features)}. Received {k!r}."
            )

        if not isinstance(metric, str) or metric not in ("euclidean", "manhattan"):
            raise InvalidParameterError("metric must be 'euclidean' or 'manhattan'.")

        if not isinstance(voting, str) or voting not in ("uniform", "inverse_distance"):
            raise InvalidParameterError(
                "voting must be 'uniform' or 'inverse_distance'."
            )

        classes = np.unique(targets)
        feature_names = get_feature_names(X)
        original_shapes = np.shape(X), np.shape(y)

        # Store training data and class information
        self.X_train_, self.y_train_ = features.copy(), targets.copy()
        self.classes_ = classes
        self.feature_names_ = feature_names
        self.n_samples_, self.n_features_ = features.shape
        self.n_classes_ = len(classes)

        # Record input transformations
        self.original_X_shape_, self.original_y_shape_ = original_shapes
        self.X_shape_, self.y_shape_ = features.shape, targets.shape

        # Store training configuration
        self.n_neighbors_ = int(k)
        self.metric_ = metric
        self.voting_ = voting

    def predict(self, X):
        """Return the class with the highest vote total for each query.

        If classes tie, the first tied class in nearest-neighbour order wins.

        Parameters
        ----------
        X : array-like
            Samples in training feature order. A flat list represents
            one query for a multi-feature model or a batch for one feature.

        Returns
        -------
        ndarray of shape (n_queries,)
            One predicted label per query.
        """
        X = self._validate_queries(X)
        predictions = []

        for q in X:
            votes, _, _, _ = self._calculate_votes(q)
            predictions.append(max(votes, key=votes.get))

        return np.array(predictions, dtype=self.y_train_.dtype)

    def predict_proba(self, X):
        r"""Estimate class probabilities from each class's share of the vote.

        Parameters
        ----------
        X : array-like
            Query samples in the same format as ``predict()``.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            One row per query. Columns follow ``classes_``. A class with
            no votes receives zero probability.

        Notes
        -----
        .. math::

            P(c \mid q) = \frac{\text{vote weight for class } c}
                                {\text{total vote weight}}
        """
        X = self._validate_queries(X)
        scores = np.empty((len(X), self.n_classes_))

        for i, q in enumerate(X):
            votes, _, _, _ = self._calculate_votes(q)
            scores[i] = [votes.get(label, 0.0) for label in self.classes_]

        with np.errstate(under="ignore"):
            return scores / scores.sum(axis=1, keepdims=True)

    def kneighbors(self, X):
        """Find the k closest training samples to each query.

        Parameters
        ----------
        X : array-like
            Query samples in the same format as ``predict()``.

        Returns
        -------
        distances : ndarray of shape (n_queries, k)
            Distances from nearest to farthest. Ties follow training order.
        indices : ndarray of shape (n_queries, k)
            Zero-based row positions in ``X_train_``, paired with the distances.
        """
        X = self._validate_queries(X)
        shape = (len(X), self.n_neighbors_)
        distances = np.empty(shape)
        indices = np.empty(shape, dtype=np.intp)

        for i, q in enumerate(X):
            distances[i], indices[i] = self._find_neighbors(q)

        return distances, indices

    def summary(self):
        """Print the training settings, input features and class counts.

        Show up to 20 features and 20 classes. Group any remaining
        classes into one row and calculate percentages over all samples.
        """
        self._check_trained()
        limit = 20

        # Calculate class distribution
        counts = Counter(self.y_train_)
        rows = [(str(label), counts[label]) for label in self.classes_[:limit]]

        if self.n_classes_ > limit:
            remaining = self.n_samples_ - sum(count for _, count in rows)
            rows.append(("(Remaining classes)", remaining))

        # Format output
        width = max(20, max(len(label) for label, _ in rows) + 2)
        divider = "-" * (width + 31)
        voting = self.voting_.replace("_", " ").title()

        # Model information
        print("K-Nearest Neighbors - Summary")
        print(divider)
        print("\nModel Information")
        print(f"    Training samples    {self.n_samples_}")
        print(f"    Input features      {self.n_features_}")
        print(f"    Unique classes      {self.n_classes_}")

        # Training configuration
        print("\nTraining Configuration")
        print(divider)
        print(f"    Neighbors (k)       {self.n_neighbors_}")
        print(f"    Distance metric     {self.metric_.title()}")
        print(f"    Voting strategy     {voting}")

        # Input features
        print("\nInput Features")
        print(divider)
        for i in range(min(self.n_features_, limit)):
            feature = f"x{i + 1}"
            if self.feature_names_ is None:
                print(f"    {feature}")
            else:
                print(f"    {feature:<20}{self.feature_names_[i]}")

        if self.n_features_ > limit:
            print(f"    Features omitted: {self.n_features_ - limit}")

        # Class distribution
        print("\nClass Distribution")
        print(divider)
        print(f"    {'Class':<{width}}{'Samples':>12}{'Percentage':>15}")
        for label, count in rows:
            print(f"    {label:<{width}}{count:>12}{count / self.n_samples_:>15.2%}")

        print(divider)
        print(f"    {'Total':<{width}}{self.n_samples_:>12}{'100.00%':>15}")

        # Learning strategy
        print("\nLearning Strategy")
        print(divider)
        print("    Instance-based learning\n")
        print("    KNN stores a copy of each training sample and its")
        print("    class label. At prediction time, the nearest")
        print("    training samples vote on the class of the query.")

    def show_shapes(self, X=None, *, show_math=False):
        """Show training shapes and, if X is supplied, prediction shapes.

        Set show_math=True to trace one query and the full batch without
        running predictions. If X is omitted, use the training data as queries.
        """
        self._check_trained()

        if not isinstance(show_math, (bool, np.bool_)):
            raise InvalidParameterError("show_math must be True or False.")

        def describe_shape(shape):
            rows, columns = shape
            samples = "sample" if rows == 1 else "samples"
            features = "feature" if columns == 1 else "features"
            return f"{rows} {samples} with {columns} {features} per sample"

        def format_shape(original, validated):
            if original == validated:
                return f"{original} (unchanged)"
            return f"{original} → {validated}"

        n_queries = self.n_samples_
        divider = "-" * 51

        output = textwrap.dedent(f"""\
            K-Nearest Neighbors - Shapes
            {divider}

            Training Data

                {describe_shape(self.X_shape_)}

                Features (X)        {format_shape(self.original_X_shape_, self.X_shape_)}
                Targets (y)         {format_shape(self.original_y_shape_, self.y_shape_)}
                Unique classes      {self.classes_.shape}
        """)

        # Count queries after validation, since flat inputs can be reshaped.
        if X is not None:
            queries = self._validate_queries(X)
            n_queries = len(queries)

            output += textwrap.dedent(f"""
                Prediction Data

                    {describe_shape(queries.shape)}

                    Features (X)        {format_shape(np.shape(X), queries.shape)}
                    Predictions         {(n_queries,)} (one per sample)
                    Probabilities       {(n_queries, self.n_classes_)} (one per class per sample)
            """)

        if show_math:
            k = self.n_neighbors_
            source = "training data as queries" if X is None else "prediction data"
            metric = self.metric_.title()
            voting = self.voting_.replace("_", " ").title()

            output += textwrap.dedent(f"""
                Prediction Math ({source})
                {divider}

                Step 1 - Calculate {metric} distances

                    Training features       {self.X_shape_}
                    One query               {(self.n_features_,)}
                    Feature differences     {self.X_shape_}
                    Distances               {(self.n_samples_,)} (one per training sample)

                Step 2 - Select nearest neighbors (k = {k})

                    Neighbor distances      {(k,)}
                    Neighbor indices        {(k,)}
                    Neighbor labels         {(k,)}

                Step 3 - Calculate class probabilities

                    Voting strategy         {voting}
                    Neighbor weights        {(k,)}
                    Class probabilities     {self.classes_.shape} (one per class)

                Step 4 - Predict a class

                    The class with the highest voting score wins.
                    Predicted label         scalar

                Step 5 - Collect results for the full batch

                    Neighbor distances      {(n_queries, k)}
                    Neighbor indices        {(n_queries, k)}
                    Class probabilities     {(n_queries, self.n_classes_)}
                    Predictions             {(n_queries,)}
            """)

        print(output, end="")

    def explain(self, X, *, sample_index=0):
        """Print how the nearest neighbours voted for one prediction.

        Parameters
        ----------
        X : array-like
            Query samples in the same format as ``predict()``.
        sample_index : int, default=0
            Zero-based position of the query to explain, even for pandas inputs.

        Notes
        -----
        Training indices start at zero. Only the displayed numbers are rounded.
        The model uses full precision to calculate votes and probabilities.

        Examples
        --------
        >>> from mylo.classification import KNearestNeighbors
        >>> model = KNearestNeighbors()
        >>> model.train([1, 2, 5, 10], ["Cat", "Cat", "Dog", "Dog"])
        >>> model.explain([4])  # doctest: +ELLIPSIS
        K-Nearest Neighbors - Step-by-Step Prediction
        ...
            Final prediction    Cat
        """
        queries = self._validate_queries(X)
        if (
            not isinstance(sample_index, (int, np.integer))
            or isinstance(sample_index, (bool, np.timedelta64))
            or not 0 <= sample_index < len(queries)
        ):
            raise InvalidParameterError(
                f"sample_index must be an integer from 0 to {len(queries) - 1}."
            )

        query = queries[sample_index]
        votes, distances, indices, weights = self._calculate_votes(query)
        winner = max(votes, key=votes.get)
        scores = np.array([votes.get(label, 0.0) for label in self.classes_])
        total = scores.sum()
        with np.errstate(under="ignore"):
            probabilities = scores / total

        print("K-Nearest Neighbors - Step-by-Step Prediction")
        print("-" * 51)
        print(f"Sample {sample_index}    {query.tolist()}")

        print(f"\nStep 1 - Find nearest neighbours (k = {self.n_neighbors_})")
        print(f"    Distance metric    {self.metric_.title()}")
        print("    Equal distances follow training order.")

        print("\nStep 2 - Calculate each neighbour's voting weight")
        if self.voting_ == "uniform":
            print("    Uniform voting gives each neighbour a weight of 1.")
        elif distances[0] == 0:
            print("    With inverse-distance voting, only exact matches vote here.")
            print("    Each exact match gets 1. Other neighbours get 0.")
        else:
            print("    Inverse-distance weight = nearest distance / distance")
            print(f"    Nearest distance = {distances[0]:.6g}")

        print(
            f"\n    {'Training index':<16}{'Distance':>12}{'Weight':>12}"
            "    Class and training features"
        )
        contributions = {label: [] for label in self.classes_}
        for i, distance, weight in zip(indices, distances, weights, strict=True):
            label = self.y_train_[i]
            contributions[label].append(f"{weight:.6g}")
            print(
                f"    {i:<16}{distance:>12.6g}{weight:>12.6g}    "
                f"{label}    {self.X_train_[i].tolist()}"
            )

        def format_weight(value):
            # Keep small votes visible and use the same precision for all totals.
            if value < 1:
                return f"{value:.6g}"
            return f"{value:.6f}".rstrip("0").rstrip(".")

        print("\nStep 3 - Calculate class probabilities")
        print("\n    Class weights")
        width = max(len(str(label)) for label in self.classes_) + 4
        class_weights = [format_weight(score) for score in scores]
        for label, score in zip(self.classes_, class_weights, strict=True):
            terms = " + ".join(contributions[label]) or "0"
            print(f"        {str(label):<{width}}{terms} = {score}")

        total_text = format_weight(total)
        print(f"\n    Total weight = {total_text}")
        print("\n    Class probabilities")
        for label, score, probability in zip(
            self.classes_, class_weights, probabilities, strict=True
        ):
            print(
                f"        {str(label):<{width}}{score} / {total_text} = {probability:.6g}"
            )

        print("\nStep 4 - Choose the class with the highest total weight\n")
        if np.count_nonzero(scores == votes[winner]) > 1:
            print(
                f"    The vote is tied. {winner} appears first among the tied classes"
            )
            print("    in nearest-neighbour order.")
        print(f"    Final prediction    {winner}")

    def _find_neighbors(self, q):
        """Find the k closest training samples to a single query."""
        with np.errstate(over="ignore", under="ignore"):
            differences = self.X_train_ - q
            if self.metric_ == "euclidean":
                distances = np.hypot.reduce(differences, axis=1)
            else:
                distances = np.sum(np.abs(differences), axis=1)

        # Preserve training order when distances are equal
        indices = np.argsort(distances, kind="stable")[: self.n_neighbors_]
        nearest = distances[indices]

        if not np.isfinite(nearest).all():
            raise ValueError(
                "Could not compute finite distances for the nearest neighbours."
            )
        return nearest, indices

    def _calculate_votes(self, q):
        """Return class votes and the neighbours and weights behind them."""
        distances, indices = self._find_neighbors(q)
        labels = self.y_train_[indices]

        # Determine each neighbour's voting weight
        if self.voting_ == "uniform":
            weights = np.ones_like(distances)
        elif distances[0] == 0:
            weights = (distances == 0).astype(float)
        else:
            with np.errstate(under="ignore"):
                weights = distances[0] / distances

        # Accumulate votes for each class
        votes = {}
        for label, weight in zip(labels, weights, strict=True):
            votes[label] = votes.get(label, 0.0) + weight
        return votes, distances, indices, weights

    def _validate_queries(self, X):
        """Check that query features match the training data."""
        self._check_trained()
        return validate_X(
            X, n_features=self.n_features_, feature_names=self.feature_names_
        )

    def _check_trained(self):
        """Require training before prediction or inspection."""
        if self.X_train_ is None or self.y_train_ is None:
            raise NotTrainedError("Call train() before using this method.")
