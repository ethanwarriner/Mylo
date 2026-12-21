import textwrap
from collections import Counter

import numpy as np

from mylo._validation import get_feature_names, validate_X, validate_X_y
from mylo.exceptions import InvalidParameterError, NotTrainedError


class KNearestNeighbors:
    r"""
    K-Nearest Neighbors (KNN) classifier.

    Classify unseen samples by examining the class labels of their nearest
    training observations.

    KNN is a supervised, instance-based learning algorithm that retains
    training observations and performs distance calculations during
    prediction. It supports binary and multiclass classification using
    numerical or string class labels.

    Mylo supports Euclidean and Manhattan distance metrics, along with
    uniform and inverse-distance weighted voting.

    Attributes
    ----------
    X_train_ : numpy.ndarray of shape (n_samples, n_features) or None
        Independent copy of the validated training features.

    y_train_ : numpy.ndarray of shape (n_samples,) or None
        Independent copy of the validated training class labels.

    classes_ : numpy.ndarray of shape (n_classes,) or None
        Unique class labels in sorted order. This ordering determines
        the columns returned by ``predict_proba()``.

    n_classes_ : int or None
        Number of unique classes observed during training.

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

    n_neighbors_ : int or None
        Number of nearest neighbours considered during classification.

    metric_ : str or None
        Distance metric selected during training.

    voting_ : str or None
        Voting strategy selected during training.

    Notes
    -----
    Given a training dataset containing :math:`n` samples and :math:`d`
    features, KNN calculates the distance between an unseen sample
    :math:`\mathbf{q}` and each training sample :math:`\mathbf{x}_i`.

    The Euclidean distance is defined as

    .. math::

        d(\mathbf{q}, \mathbf{x}_i)
        = \sqrt{\sum_{j=1}^{d}(q_j - x_{ij})^2}

    The Manhattan distance is defined as

    .. math::

        d(\mathbf{q}, \mathbf{x}_i)
        = \sum_{j=1}^{d}|q_j - x_{ij}|

    Let :math:`N_k(\mathbf{q})` represent the indices of the :math:`k`
    nearest training samples.

    The voting score for a class :math:`c` is

    .. math::

        S_c(\mathbf{q})
        = \sum_{i \in N_k(\mathbf{q})}
        w_i \mathbb{1}(y_i = c)

    where :math:`w_i` is the voting weight of neighbour :math:`i` and
    :math:`\mathbb{1}(y_i = c)` equals one when the neighbour belongs
    to class :math:`c` and zero otherwise.

    Under uniform voting, every neighbour receives an equal weight.

    Under inverse-distance weighted voting, closer neighbours receive
    greater weight. When exact matches exist, only those exact matches
    participate in voting.

    The predicted class is the class with the highest voting score.

    .. math::

        \hat{y} = \arg\max_{c \in C} S_c(\mathbf{q})

    Equal distances preserve the original training sample order.
    Voting ties are resolved in favour of the tied class encountered
    first among the ordered nearest neighbours.

    Smaller values of :math:`k` make predictions more sensitive to
    individual observations and noise. Larger values generally produce
    smoother decision boundaries but may overlook local patterns.

    Feature scaling is recommended when features have substantially
    different numerical ranges. Features with larger magnitudes may
    otherwise dominate distance calculations.

    Learned attributes are populated after a successful call to
    ``train()``. Retraining replaces the previously stored training
    observations and configuration.

    Examples
    --------
    Train a KNN classifier using numerical class labels.

    >>> from mylo.classification import KNearestNeighbors
    >>> X = [[1], [2], [3], [8], [9], [10]]
    >>> y = [0, 0, 0, 1, 1, 1]
    >>> model = KNearestNeighbors()
    >>> model.train(X, y, k=3)

    Predict the classes of unseen samples.

    >>> model.predict([[2], [9]])
    array([0, 1])

    Inspect the available classes.

    >>> model.classes_
    array([0, 1])

    Calculate class probabilities.

    >>> model.predict_proba([[2], [9]])
    array([[1., 0.],
           [0., 1.]])

    Inspect the nearest neighbours of a sample.

    >>> distances, indices = model.kneighbors([[4]])
    >>> distances
    array([[1., 2., 3.]])
    >>> indices
    array([[2, 1, 0]])

    Train a multiclass classifier using string labels.

    >>> X = [[1], [2], [5], [6], [9], [10]]
    >>> y = ["Bird", "Bird", "Cat", "Cat", "Dog", "Dog"]
    >>> model.train(X, y, k=3)
    >>> model.predict([[1], [5], [10]]).tolist()
    ['Bird', 'Cat', 'Dog']

    Configure Manhattan distance and inverse-distance weighted voting.

    >>> model.train(X, y, k=3, metric="manhattan", voting="inverse_distance")
    >>> model.predict([[1], [5], [10]]).tolist()
    ['Bird', 'Cat', 'Dog']
    """

    def __init__(self):
        self.X_train_ = None
        self.y_train_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.n_samples_ = None
        self.n_features_ = None
        self.feature_names_ = None
        self.original_X_shape_ = None
        self.original_y_shape_ = None
        self.X_shape_ = None
        self.y_shape_ = None
        self.n_neighbors_ = None
        self.metric_ = None
        self.voting_ = None

    def train(self, X, y, k=3, metric="euclidean", voting="uniform"):
        r"""
        Train the classifier by storing observations and class labels.

        K-Nearest Neighbors uses instance-based learning. Training retains
        the observed samples and their corresponding class labels for
        future distance calculations and predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples,)
            Training features. Accepts Python lists, NumPy arrays and
            pandas DataFrames or Series.

            Each row represents a sample and each column represents a
            feature. One-dimensional inputs are automatically reshaped
            according to the number of target values.

        y : array-like of shape (n_samples,) or (n_samples, 1)
            Class labels corresponding to the training samples.

            Supports numerical, string and boolean class labels.
            A single-column target matrix is automatically converted
            into a one-dimensional vector.

        k : int, default=3
            Number of nearest neighbours considered when classifying
            an unseen sample.

            Must be a positive integer that does not exceed the number
            of training samples.

            Smaller values make predictions more sensitive to local
            patterns and individual observations. Larger values
            generally produce smoother decision boundaries.

        metric : {"euclidean", "manhattan"}, default="euclidean"
            Distance metric used to determine the nearest neighbours.

            - ``"euclidean"`` calculates the straight-line distance
              between two observations.
            - ``"manhattan"`` calculates the sum of the absolute
              differences between corresponding feature values.

        voting : {"uniform", "inverse_distance"}, default="uniform"
            Strategy used to determine each neighbour's contribution
            to the classification.

            - ``"uniform"`` assigns equal voting weight to every
              neighbour.
            - ``"inverse_distance"`` assigns greater voting weight
              to closer neighbours.

            When using inverse-distance voting, exact matches receive
            equal voting weight and all non-matching neighbours
            receive zero weight whenever an exact match exists among
            the selected neighbours.

        Returns
        -------
        None
            Stores the training observations, learned attributes and
            training configuration on the classifier.

        Raises
        ------
        InvalidShapeError
            If the training inputs have invalid dimensions, are empty
            or contain incompatible numbers of samples.

        FeatureMismatchError
            If the training features contain duplicate column names.

        InvalidParameterError
            If ``k``, ``metric`` or ``voting`` is invalid.

        ValueError
            If the training features contain non-numerical or
            non-finite values, or the target labels are invalid.

        Notes
        -----
        Given a training dataset

        .. math::

            \mathcal{D} =
            \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2),
            \ldots, (\mathbf{x}_n, y_n)\}

        each training observation :math:`\mathbf{x}_i` is associated
        with a class label :math:`y_i`.

        The feature matrix and target vector are stored as

        .. math::

            X \in \mathbb{R}^{n \times d}

        .. math::

            \mathbf{y} \in C^n

        where :math:`n` is the number of training samples, :math:`d`
        is the number of features and :math:`C` is the set of unique
        class labels.

        Training does not require an iterative optimization procedure.
        The stored observations are used directly during prediction.

        Independent copies of the validated training features and
        targets are retained. Subsequent modifications to the original
        inputs do not affect the trained classifier.

        Retaining the training observations requires
        :math:`O(nd + n)` storage for the feature matrix and target
        vector.

        Feature scaling is recommended when input features have
        substantially different numerical ranges. Scaling statistics
        should be learned exclusively from the training data to
        prevent data leakage.

        A successful call to ``train()`` replaces all previously
        learned attributes and training configuration. Failed input
        or parameter validation preserves the previous training state.

        Examples
        --------
        Train a binary classifier.

        >>> from mylo.classification import KNearestNeighbors
        >>> X = [[1], [2], [3], [8], [9], [10]]
        >>> y = [0, 0, 0, 1, 1, 1]
        >>> model = KNearestNeighbors()
        >>> model.train(X, y, k=3)

        Inspect the learned attributes.

        >>> model.classes_
        array([0, 1])
        >>> model.n_classes_
        2
        >>> model.n_samples_
        6
        >>> model.n_features_
        1

        Inspect the training configuration.

        >>> model.n_neighbors_
        3
        >>> model.metric_
        'euclidean'
        >>> model.voting_
        'uniform'

        Train using one-dimensional features and column-vector targets.

        >>> X = [1, 2, 3, 8, 9, 10]
        >>> y = [[0], [0], [0], [1], [1], [1]]
        >>> model.train(X, y)
        >>> model.original_X_shape_
        (6,)
        >>> model.X_shape_
        (6, 1)
        >>> model.original_y_shape_
        (6, 1)
        >>> model.y_shape_
        (6,)

        Retrain using string labels and a different configuration.

        >>> X = [[1, 2], [2, 3], [8, 9], [9, 10]]
        >>> y = ["Cat", "Cat", "Dog", "Dog"]
        >>> model.train(
        ...     X,
        ...     y,
        ...     k=1,
        ...     metric="manhattan",
        ...     voting="inverse_distance",
        ... )
        >>> model.classes_.tolist()
        ['Cat', 'Dog']
        >>> model.n_features_
        2
        >>> model.n_neighbors_
        1
        >>> model.metric_
        'manhattan'
        >>> model.voting_
        'inverse_distance'
        """
        # Retrieve feature names and validate training data
        feature_names = get_feature_names(X)
        features, targets = validate_X_y(X, y, task="classification")

        # Validate training parameters
        self._validate_parameters(k, metric, voting, features.shape[0])

        # Record original input shapes
        original_X_shape = np.shape(X)
        original_y_shape = np.shape(y)

        # Identify unique class labels
        classes = np.unique(targets)

        # Store independent copies of training data
        self.X_train_ = features.copy()
        self.y_train_ = targets.copy()

        # Store learned attributes
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_samples_, self.n_features_ = features.shape
        self.feature_names_ = feature_names

        # Store original and validated input shapes
        self.original_X_shape_ = original_X_shape
        self.original_y_shape_ = original_y_shape
        self.X_shape_ = features.shape
        self.y_shape_ = targets.shape

        # Store training configuration
        self.n_neighbors_ = int(k)
        self.metric_ = metric
        self.voting_ = voting

    def predict(self, X):
        r"""
        Predict the class label of each unseen sample.

        Identify the nearest training observations using the configured
        distance metric and determine the predicted class according to
        the selected voting strategy.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_features,)
            Input features for prediction. Accepts Python lists, NumPy
            arrays and pandas DataFrames or Series.

            Each row represents a sample and each column represents
            a feature.

            For a model trained on one feature, a one-dimensional
            input represents multiple samples. For a model trained
            on multiple features, a one-dimensional input represents
            a single sample.

            The number of features must match the training data.
            When both training and prediction inputs contain feature
            names, their names and ordering must match.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted class label for each input sample, preserving
            the data type of the validated training labels.

        Raises
        ------
        NotTrainedError
            If the classifier has not been trained.

        InvalidShapeError
            If the input is empty or has invalid dimensions.

        FeatureMismatchError
            If the number, names or ordering of features are
            incompatible with the training data.

        ValueError
            If the input contains non-numerical or non-finite values,
            or the selected neighbour distances cannot be represented
            as finite numbers.

        See Also
        --------
        train : Store training observations and configure the classifier.
        predict_proba : Calculate estimated class probabilities.
        kneighbors : Retrieve nearest neighbour distances and indices.

        Notes
        -----
        For each unseen sample :math:`\mathbf{q}`, the classifier
        calculates its distance to every training observation and
        selects the :math:`k` nearest neighbours.

        Let :math:`N_k(\mathbf{q})` represent the indices of these
        neighbours and :math:`C` represent the set of known classes.

        The voting score for each class :math:`c \in C` is

        .. math::

            S_c(\mathbf{q}) =
            \sum_{i \in N_k(\mathbf{q})}
            w_i \mathbb{1}(y_i = c)

        where :math:`w_i` is the voting weight assigned to neighbour
        :math:`i` and :math:`y_i` is its corresponding class label.

        The indicator function is defined as

        .. math::

            \mathbb{1}(y_i = c) =
            \begin{cases}
                1 & \text{if } y_i = c \\
                0 & \text{otherwise}
            \end{cases}

        This ensures that each neighbour contributes exclusively
        to the voting score of its own class.

        **Uniform voting**

        Every neighbour contributes an equal weight.

        .. math::

            w_i = 1

        The voting score is therefore the number of neighbours
        belonging to each class.

        **Inverse-distance weighted voting**

        Closer neighbours contribute greater voting weight.

        For strictly positive distances, the conventional weight is

        .. math::

            w_i = \frac{1}{d_i}

        where :math:`d_i` is the distance between the unseen sample
        and neighbour :math:`i`.

        Mylo uses an equivalent scaled representation to reduce the
        risk of numerical overflow.

        .. math::

            w_i = \frac{d_{\min}}{d_i}

        Multiplying every weight by the same positive constant
        preserves the relative voting scores and predicted class.

        If one or more selected neighbours have zero distance, only
        those exact matches participate in voting. Each exact match
        receives a weight of one and all remaining neighbours receive
        a weight of zero.

        **Class selection**

        The predicted class is the class with the highest voting score.

        .. math::

            \hat{y} = \arg\max_{c \in C} S_c(\mathbf{q})

        In the implementation, voting scores are accumulated in a
        dictionary whose keys represent class labels. The class
        associated with the largest accumulated value is selected.

        **Tie-breaking**

        Neighbours with equal distances retain their original training
        order through stable sorting.

        When multiple classes receive the same highest voting score,
        the tied class encountered first among the ordered nearest
        neighbours is selected.

        **Computational complexity**

        For a training dataset containing :math:`n` samples and
        :math:`d` features, calculating distances requires
        :math:`O(nd)` operations per query.

        Sorting the calculated distances requires up to
        :math:`O(n \log n)` operations, while accumulating neighbour
        votes requires :math:`O(k)` operations on average.

        For :math:`m` query samples, the overall time complexity is

        .. math::

            O\left(m(nd + n \log n + k)\right)

        Query samples are processed individually to avoid allocating
        a complete pairwise distance matrix.

        Examples
        --------
        Predict numerical class labels.

        >>> from mylo.classification import KNearestNeighbors
        >>> X = [[1], [2], [3], [8], [9], [10]]
        >>> y = [0, 0, 0, 1, 1, 1]
        >>> model = KNearestNeighbors()
        >>> model.train(X, y, k=3)
        >>> model.predict([[2], [9]])
        array([0, 1])

        Predict multiple samples using a one-dimensional input.

        >>> model.predict([1, 2, 8, 9])
        array([0, 0, 1, 1])

        Predict string class labels using multiple features.

        >>> X = [[1, 2], [2, 3], [8, 9], [9, 10]]
        >>> y = ["Cat", "Cat", "Dog", "Dog"]
        >>> model.train(X, y, k=1)
        >>> model.predict([[1, 3], [8, 10]]).tolist()
        ['Cat', 'Dog']

        Predict a single sample containing multiple features.

        >>> model.predict([1, 3]).tolist()
        ['Cat']

        Explore how changing the number of neighbours affects
        the predicted class.

        >>> X = [[5], [0], [3], [8], [10]]
        >>> y = ["Cat", "Dog", "Cat", "Dog", "Dog"]
        >>> model.train(X, y, k=1)
        >>> model.predict([[1]]).tolist()
        ['Dog']
        >>> model.train(X, y, k=3)
        >>> model.predict([[1]]).tolist()
        ['Cat']
        >>> model.train(X, y, k=5)
        >>> model.predict([[1]]).tolist()
        ['Dog']

        Compare uniform and inverse-distance weighted voting.

        >>> X = [[0.5], [2.0], [4.0]]
        >>> y = ["Cat", "Dog", "Dog"]
        >>> model.train(X, y, k=3, voting="uniform")
        >>> model.predict([[0]]).tolist()
        ['Dog']
        >>> model.train(X, y, k=3, voting="inverse_distance")
        >>> model.predict([[0]]).tolist()
        ['Cat']
        """
        X = self._validate_queries(X)

        predictions = []

        for q in X:
            class_votes = self._calculate_votes(q)

            # Select the class with the highest vote count
            predicted_class = max(class_votes, key=class_votes.get)

            predictions.append(predicted_class)

        return np.array(predictions, dtype=self.y_train_.dtype)

    def predict_proba(self, X):
        r"""
        Estimate class probabilities for each unseen sample.

        Calculate the voting score of every known class among the
        nearest neighbours and normalize the scores into a probability
        distribution.

        Supports both uniform and inverse-distance weighted voting.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_features,)
            Input features for probability estimation. Accepts Python
            lists, NumPy arrays and pandas DataFrames or Series.

            Each row represents a sample and each column represents
            a feature.

            For a model trained on one feature, a one-dimensional
            input represents multiple samples. For a model trained
            on multiple features, a one-dimensional input represents
            a single sample.

            The number of features must match the training data.
            When both training and prediction inputs contain feature
            names, their names and ordering must match.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Estimated probability of each sample belonging to every
            known class.

            Each row corresponds to an input sample and each column
            corresponds to a class in the order given by ``classes_``.

            Classes receiving no voting weight are assigned a
            probability of zero.

            Each probability lies between zero and one, and each row
            sums to one within floating-point precision.

        Raises
        ------
        NotTrainedError
            If the classifier has not been trained.

        InvalidShapeError
            If the input is empty or has invalid dimensions.

        FeatureMismatchError
            If the number, names or ordering of features are
            incompatible with the training data.

        ValueError
            If the input contains non-numerical or non-finite values,
            or the selected neighbour distances cannot be represented
            as finite numbers.

        See Also
        --------
        train : Store training observations and configure the classifier.
        predict : Predict the class label of each unseen sample.
        kneighbors : Retrieve nearest neighbour distances and indices.

        Notes
        -----
        Let :math:`N_k(\mathbf{q})` represent the indices of the
        :math:`k` nearest neighbours of an unseen sample
        :math:`\mathbf{q}`.

        The voting score for a class :math:`c` is defined as

        .. math::

            S_c(\mathbf{q}) =
            \sum_{i \in N_k(\mathbf{q})}
            w_i \mathbb{1}(y_i = c)

        where :math:`w_i` is the voting weight assigned to neighbour
        :math:`i` and :math:`y_i` is its corresponding class label.

        The estimated probability of the sample belonging to class
        :math:`c` is calculated by dividing its voting score by the
        total voting score across all known classes.

        .. math::

            \hat{P}(y=c \mid \mathbf{q}) =
            \frac{S_c(\mathbf{q})}
            {\sum_{j \in C} S_j(\mathbf{q})}

        where :math:`C` represents the set of known classes.

        **Uniform voting**

        Every neighbour contributes an equal voting weight.

        .. math::

            w_i = 1

        The probability of a class is therefore the proportion of
        selected neighbours belonging to that class.

        .. math::

            \hat{P}(y=c \mid \mathbf{q}) =
            \frac{
                \sum_{i \in N_k(\mathbf{q})}
                \mathbb{1}(y_i = c)
            }{k}

        For example, suppose five nearest neighbours have the
        following class labels.

        .. math::

            [\text{Cat}, \text{Dog}, \text{Cat},
            \text{Bird}, \text{Cat}]

        The corresponding probabilities are

        .. math::

            \hat{P}(\text{Bird}) = \frac{1}{5} = 0.2

        .. math::

            \hat{P}(\text{Cat}) = \frac{3}{5} = 0.6

        .. math::

            \hat{P}(\text{Dog}) = \frac{1}{5} = 0.2

        **Inverse-distance weighted voting**

        Each neighbour contributes a voting weight inversely
        proportional to its distance from the unseen sample.

        For strictly positive distances, the estimated probability
        becomes

        .. math::

            \hat{P}(y=c \mid \mathbf{q}) =
            \frac{
                \sum_{i \in N_k(\mathbf{q})}
                \frac{1}{d_i}\mathbb{1}(y_i = c)
            }{
                \sum_{i \in N_k(\mathbf{q})}
                \frac{1}{d_i}
            }

        Multiplying every weight by the same positive constant leaves
        the normalized probabilities unchanged. Mylo uses this property
        to reduce the risk of numerical overflow.

        **Zero-distance neighbours**

        When one or more selected neighbours exactly match the query
        sample, inverse-distance weights would involve division by zero.

        In this situation, only exact matches contribute to the
        probability distribution. Each exact match receives equal
        voting weight.

        **Probability normalization**

        The implementation retrieves voting scores in the order
        defined by ``classes_`` and assigns zero to classes that
        received no votes.

        Dividing each score by the sum of all voting scores produces
        a normalized probability distribution.

        .. math::

            \sum_{c \in C}
            \hat{P}(y=c \mid \mathbf{q}) = 1

        **Interpretation**

        The returned probabilities describe the relative voting
        support for each class within the selected neighbourhood.

        A probability of 0.8 indicates that the corresponding class
        received 80 percent of the total voting weight.

        These estimates are influenced by the number of neighbours,
        distance metric, voting strategy, feature scaling and
        distribution of the training observations.

        Neighbourhood voting proportions are not necessarily
        calibrated probabilities of real-world outcomes.

        Examples
        --------
        Calculate probabilities for a binary classification problem.

        >>> from mylo.classification import KNearestNeighbors
        >>> X = [[1], [2], [3], [8], [9], [10]]
        >>> y = [0, 0, 0, 1, 1, 1]
        >>> model = KNearestNeighbors()
        >>> model.train(X, y, k=3)
        >>> model.classes_
        array([0, 1])
        >>> model.predict_proba([[2], [9]])
        array([[1., 0.],
               [0., 1.]])

        Calculate probabilities for a multiclass classification problem.

        >>> X = [[1], [2], [3], [8], [9], [10]]
        >>> y = ["Cat", "Cat", "Dog", "Bird", "Bird", "Bird"]
        >>> model.train(X, y, k=3)
        >>> model.classes_.tolist()
        ['Bird', 'Cat', 'Dog']
        >>> probabilities = model.predict_proba([[1], [9]])
        >>> probabilities.round(4)
        array([[0.    , 0.6667, 0.3333],
               [1.    , 0.    , 0.    ]])

        Verify the output dimensions and probability sums.

        >>> probabilities.shape
        (2, 3)
        >>> probabilities.sum(axis=1)
        array([1., 1.])

        Compare uniform and inverse-distance weighted probabilities.

        >>> X = [[0.5], [2.0], [4.0]]
        >>> y = ["Cat", "Dog", "Dog"]
        >>> model.train(X, y, k=3, voting="uniform")
        >>> model.predict_proba([[0]]).round(4)
        array([[0.3333, 0.6667]])

        >>> model.train(X, y, k=3, voting="inverse_distance")
        >>> model.predict_proba([[0]]).round(4)
        array([[0.7273, 0.2727]])

        Calculate probabilities when an exact match exists.

        >>> model.predict_proba([[2]])
        array([[0., 1.]])

        Calculate probabilities when multiple exact matches have
        different class labels.

        >>> X = [[1], [1], [1], [2], [3]]
        >>> y = ["Cat", "Dog", "Cat", "Dog", "Dog"]
        >>> model.train(X, y, k=5, voting="inverse_distance")
        >>> model.predict_proba([[1]]).round(4)
        array([[0.6667, 0.3333]])
        """
        X = self._validate_queries(X)

        class_probabilities = []

        for q in X:
            class_votes = self._calculate_votes(q)

            # Retrieve vote counts in consistent class order
            votes = np.array([class_votes.get(label, 0.0) for label in self.classes_])

            # Normalize voting scores into probabilities
            with np.errstate(under="ignore"):
                probabilities = votes / np.sum(votes)

            class_probabilities.append(probabilities)

        return np.array(class_probabilities)

    def kneighbors(self, X):
        r"""
        Find the nearest training neighbours of each input sample.

        Calculate the distance between each query sample and every
        training observation using the configured distance metric.

        Return the distances and original training indices of the
        selected neighbours, ordered from nearest to furthest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_features,)
            Query samples for which the nearest neighbours should
            be identified.

            Accepts Python lists, NumPy arrays and pandas DataFrames
            or Series.

            Each row represents a sample and each column represents
            a feature.

            For a model trained on one feature, a one-dimensional
            input represents multiple samples. For a model trained
            on multiple features, a one-dimensional input represents
            a single sample.

            The number of features must match the training data.
            When both training and query inputs contain feature names,
            their names and ordering must match.

        Returns
        -------
        distances : numpy.ndarray of shape (n_samples, n_neighbors)
            Distances between each query sample and its nearest
            training observations, sorted in ascending order.

        indices : numpy.ndarray of shape (n_samples, n_neighbors)
            Original training indices of the selected neighbours.

            Each index corresponds to the distance at the same
            position in ``distances`` and can be used to retrieve
            training observations and their associated class labels.

        Raises
        ------
        NotTrainedError
            If the classifier has not been trained.

        InvalidShapeError
            If the input is empty or has invalid dimensions.

        FeatureMismatchError
            If the number, names or ordering of features are
            incompatible with the training data.

        ValueError
            If the input contains non-numerical or non-finite values,
            or the selected neighbour distances cannot be represented
            as finite numbers.

        See Also
        --------
        train : Store training observations and configure the classifier.
        predict : Predict the class label of each unseen sample.
        predict_proba : Calculate estimated class probabilities.

        Notes
        -----
        Given a query sample

        .. math::

            \mathbf{q} = (q_1, q_2, \ldots, q_d)

        and a training observation

        .. math::

            \mathbf{x}_i = (x_{i1}, x_{i2}, \ldots, x_{id})

        the distance between the two observations is calculated
        using the distance metric selected during training.

        **Euclidean distance**

        Euclidean distance measures the straight-line distance
        between two observations in a multidimensional feature space.

        .. math::

            d(\mathbf{q}, \mathbf{x}_i)
            = \sqrt{\sum_{j=1}^{d}(q_j - x_{ij})^2}

        For example, consider two observations containing two features.

        .. math::

            \mathbf{q} = (1, 2)

        .. math::

            \mathbf{x}_i = (4, 6)

        Their Euclidean distance is

        .. math::

            d(\mathbf{q}, \mathbf{x}_i)
            = \sqrt{(1-4)^2 + (2-6)^2}

        .. math::

            = \sqrt{9 + 16} = 5

        Mylo calculates Euclidean distances using ``np.hypot.reduce()``
        to reduce the risk of numerical overflow and underflow caused
        by explicitly squaring feature differences.

        **Manhattan distance**

        Manhattan distance measures the sum of the absolute
        differences between corresponding feature values.

        .. math::

            d(\mathbf{q}, \mathbf{x}_i)
            = \sum_{j=1}^{d}|q_j - x_{ij}|

        Using the same observations, their Manhattan distance is

        .. math::

            d(\mathbf{q}, \mathbf{x}_i)
            = |1-4| + |2-6|

        .. math::

            = 3 + 4 = 7

        The implementation calculates the absolute feature differences
        using ``np.abs()`` and sums them across the feature dimension.

        **Neighbour selection**

        For a training dataset containing :math:`n` observations,
        calculating the distance to every training sample produces
        a distance vector.

        .. math::

            \mathbf{d} = [d_1, d_2, \ldots, d_n]

        The training indices are sorted according to their
        corresponding distances.

        .. math::

            d_{\pi_1} \leq d_{\pi_2} \leq \cdots \leq d_{\pi_n}

        where :math:`\pi` represents the ordered training indices.

        The first :math:`k` indices identify the nearest neighbours.

        .. math::

            N_k(\mathbf{q}) =
            (\pi_1, \pi_2, \ldots, \pi_k)

        Their corresponding distances are

        .. math::

            D_k(\mathbf{q}) =
            (d_{\pi_1}, d_{\pi_2}, \ldots, d_{\pi_k})

        The implementation uses ``np.argsort()`` with stable sorting
        to retrieve the ordered training indices. The first ``k``
        indices are then used to select the corresponding distances.

        **Equal distances**

        Training observations with equal distances retain their
        original training order.

        If multiple observations are equally distant at the selection
        boundary, observations appearing earlier in the training
        dataset are selected first.

        **Interpretation**

        The returned neighbours provide insight into which training
        observations contribute to a classification.

        Neighbour selection depends on the training features, query
        features, distance metric and number of neighbours. Class
        labels and voting strategies do not influence which
        observations are selected.

        A distance of zero indicates that a selected training
        observation has identical feature values to the query sample.

        **Computational complexity**

        For each query sample, computing distances to :math:`n`
        training observations containing :math:`d` features
        requires :math:`O(nd)` operations.

        Sorting the distances requires up to :math:`O(n \log n)`
        operations.

        For :math:`m` query samples, the overall time complexity is

        .. math::

            O\left(m(nd + n \log n)\right)

        Processing individual query samples requires :math:`O(nd)`
        temporary storage for feature differences and distance
        calculations. The returned distances and indices require
        :math:`O(mk)` storage.

        Examples
        --------
        Train a classifier and retrieve the nearest neighbours
        of a single query sample.

        >>> from mylo.classification import KNearestNeighbors
        >>> X = [[1], [2], [3], [8], [9], [10]]
        >>> y = [0, 0, 0, 1, 1, 1]
        >>> model = KNearestNeighbors()
        >>> model.train(X, y, k=3)
        >>> distances, indices = model.kneighbors([[4]])
        >>> distances
        array([[1., 2., 3.]])
        >>> indices
        array([[2, 1, 0]])

        Retrieve the corresponding training features.

        >>> model.X_train_[indices[0]]
        array([[3.],
               [2.],
               [1.]])

        Retrieve the corresponding class labels.

        >>> model.y_train_[indices]
        array([[0, 0, 0]])

        Find the nearest neighbours of multiple query samples.

        >>> distances, indices = model.kneighbors([[4], [7]])
        >>> distances
        array([[1., 2., 3.],
               [1., 2., 3.]])
        >>> indices
        array([[2, 1, 0],
               [3, 4, 5]])

        Inspect the output dimensions.

        >>> distances.shape
        (2, 3)
        >>> indices.shape
        (2, 3)

        Observe how equal distances preserve training order.

        >>> distances, indices = model.kneighbors([[2]])
        >>> distances
        array([[0., 1., 1.]])
        >>> indices
        array([[1, 0, 2]])

        Compare Euclidean and Manhattan distance metrics.

        >>> X = [[3, 3], [0, 5], [4, 3]]
        >>> y = ["Cat", "Dog", "Bird"]
        >>> model.train(X, y, k=2, metric="euclidean")
        >>> distances, indices = model.kneighbors([[0, 0]])
        >>> distances.round(4).tolist()
        [[4.2426, 5.0]]
        >>> indices
        array([[0, 1]])

        >>> model.train(X, y, k=2, metric="manhattan")
        >>> distances, indices = model.kneighbors([[0, 0]])
        >>> distances
        array([[5., 6.]])
        >>> indices
        array([[1, 0]])
        """
        X = self._validate_queries(X)

        distances = []
        indices = []

        for q in X:
            k_distances, k_indices = self._find_neighbors(q)

            distances.append(k_distances)
            indices.append(k_indices)

        return np.array(distances), np.array(indices)

    def summary(self):
        """
        Print the training configuration, features, and class distribution.

        You can call this method as soon as training succeeds. The summary
        describes the most recent successful training run and leaves the
        model unchanged.

        Returns
        -------
        None
            Prints the summary to standard output.

        Raises
        ------
        NotTrainedError
            If the model has not been trained.

        Notes
        -----
        Features appear in training column order. Classes follow the
        column order of ``predict_proba()``. The summary displays up to
        20 features and 20 classes, grouping any remaining classes into
        one row. Percentages use the full training sample count.
        """
        # Ensure the model has been trained
        self._check_trained()

        # Limit excessive output for large datasets
        limit = 20

        # Format training configuration
        metric = self.metric_.title()
        voting = self.voting_.replace("_", " ").title()

        # Calculate training class distribution
        counts = Counter(self.y_train_)

        # Preserve the same class ordering as predict_proba()
        rows = [(str(label), counts[label]) for label in self.classes_[:limit]]

        # Group remaining classes when the display limit is exceeded
        if self.n_classes_ > limit:
            remaining = self.n_samples_ - sum(count for _, count in rows)
            rows.append(("(Remaining classes)", remaining))

        # Accomodate longer class labels
        width = max(20, max(len(label) for label, _ in rows) + 2)
        divider = "-" * (width + 31)

        # Model information and training configuration
        output = textwrap.dedent(f"""\
            K-Nearest Neighbors - Summary
            {divider}

            Model Information
                {"Training samples":<20}{self.n_samples_}
                {"Input features":<20}{self.n_features_}
                {"Unique classes":<20}{self.n_classes_}

            Training Configuration
            {divider}
                {"Neighbors (k)":<20}{self.n_neighbors_}
                {"Distance metric":<20}{metric}
                {"Voting strategy":<20}{voting}

            Input Features
            {divider}
        """)

        # Display feature names when available
        for i in range(min(self.n_features_, limit)):
            feature = f"x{i + 1}"

            if self.feature_names_ is None:
                output += f"    {feature}\n"
            else:
                output += f"    {feature:<20}{self.feature_names_[i]}\n"

        if self.n_features_ > limit:
            output += f"    Features omitted: {self.n_features_ - limit}\n"

        # Class distribution
        output += f"\nClass Distribution\n{divider}\n"
        output += f"    {'Class':<{width}}{'Samples':>12}{'Percentage':>15}\n"

        for label, count in rows:
            share = count / self.n_samples_
            output += f"    {label:<{width}}{count:>12}{share:>15.2%}\n"

        # Distribution totals
        output += f"{divider}\n"
        output += f"    {'Total':<{width}}{self.n_samples_:>12}{1.0:>15.2%}\n"

        # Learning strategy
        output += textwrap.dedent(f"""
            Learning Strategy
            {divider}
                Instance-based learning

                KNN stores a copy of each training sample and its
                class label. At prediction time, the nearest
                training samples vote on the class of the query.
        """)

        print(output, end="")

    def _find_neighbors(self, q):
        """
        Find the nearest training observations for a single query.

        Calculate distances using the configured metric and select
        the nearest neighbours using stable sorting.

        Equal distances preserve the original training sample order.

        Returns
        -------
        k_distances : numpy.ndarray of shape (n_neighbors,)
            Distances to the selected neighbours in ascending order.

        k_indices : numpy.ndarray of shape (n_neighbors,)
            Original training indices of the selected neighbours.
        """
        # Calculate distances while monitoring numerical overflow
        with np.errstate(over="ignore", under="ignore"):
            if self.metric_ == "euclidean":
                distances = self._euclidean_distance(q)
            else:
                distances = self._manhattan_distance(q)

        # Preserve training order when distances are equal
        indices = np.argsort(distances, kind="stable")

        # Select the nearest neighbours
        k_indices = indices[: self.n_neighbors_]
        k_distances = distances[k_indices]

        # Ensure selected distances are representable
        if not np.isfinite(k_distances).all():
            raise ValueError(
                "Could not compute finite distances for the nearest "
                "neighbours. Feature values may exceed the supported "
                "numerical range."
            )

        return k_distances, k_indices

    def _calculate_votes(self, q):
        """
        Calculate class voting scores for a single query sample.

        Retrieve the nearest neighbours and accumulate their voting
        weights according to the configured voting strategy.

        Dictionary insertion order preserves the order in which
        classes are encountered, enabling deterministic tie-breaking.

        Returns
        -------
        dict
            Mapping of encountered class labels to their accumulated
            voting scores.
        """
        # Identify the nearest neighbors
        distances, indices = self._find_neighbors(q)

        # Retrieve their corresponding class labels
        class_labels = self.y_train_[indices]

        # Calculate individual neighbor weights
        if self.voting_ == "uniform":
            weights = np.ones_like(distances, dtype=np.float64)
        else:
            weights = self._inverse_distance_weights(distances)

        # Accumulate voting scores for each class
        class_votes = {}

        for label, weight in zip(class_labels, weights, strict=True):
            class_votes[label] = class_votes.get(label, 0.0) + weight

        return class_votes

    @staticmethod
    def _inverse_distance_weights(distances):
        r"""
        Calculate numerically stable inverse-distance voting weights.

        For strictly positive distances, calculate scaled weights using

        .. math::

            w_i = \frac{d_{\min}}{d_i}

        Scaling preserves relative voting weights while reducing the
        risk of numerical overflow.

        When zero distances exist, only exact matches receive a
        nonzero voting weight.

        Returns
        -------
        numpy.ndarray of shape (n_neighbors,)
            Voting weight assigned to each selected neighbour.
        """
        # Only exact matches participate when zero distances exist
        if np.any(distances == 0):
            return (distances == 0).astype(np.float64)

        # Scale weights to prevent reciprocal overflow
        # Negligibly small weights may safely underflow to zero
        with np.errstate(under="ignore"):
            return np.min(distances) / distances

    def _euclidean_distance(self, q):
        r"""
        Calculate Euclidean distances to all training observations.

        .. math::

            d(\mathbf{q}, \mathbf{x}_i)
            = \sqrt{\sum_{j=1}^{d}(q_j-x_{ij})^2}

        Use ``np.hypot.reduce()`` to reduce the risk of numerical
        overflow and underflow from explicitly squaring differences.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Euclidean distance to each training observation.
        """
        # Avoid overflow and underflow from explicitly squaring differences
        differences = self.X_train_ - q

        return np.hypot.reduce(differences, axis=1)

    def _manhattan_distance(self, q):
        r"""
        Calculate Manhattan distances to all training observations.

        .. math::

            d(\mathbf{q}, \mathbf{x}_i)
            = \sum_{j=1}^{d}|q_j-x_{ij}|

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Manhattan distance to each training observation.
        """
        differences = self.X_train_ - q

        return np.sum(np.abs(differences), axis=1)

    @staticmethod
    def _validate_parameters(k, metric, voting, n_samples):
        """
        Validate the nearest-neighbour training configuration.

        Ensure that the number of neighbours is a positive integer
        within the available training sample count and that the
        distance metric and voting strategy are supported.

        Raises
        ------
        InvalidParameterError
            If any training parameter is invalid.
        """
        # Validate the number of neighbours
        if (
            isinstance(k, (bool, np.bool_, np.timedelta64))
            or not isinstance(k, (int, np.integer))
            or k < 1
        ):
            raise InvalidParameterError(
                f"k must be a positive integer. Received {k!r}."
            )

        if k > n_samples:
            raise InvalidParameterError(
                "k cannot exceed the number of training samples. "
                f"Received k={k} with {n_samples} training samples."
            )

        # Validate the distance metric
        if not isinstance(metric, str) or metric not in (
            "euclidean",
            "manhattan",
        ):
            raise InvalidParameterError(
                f"metric must be 'euclidean' or 'manhattan'. Received {metric!r}."
            )

        # Validate the voting strategy
        if not isinstance(voting, str) or voting not in (
            "uniform",
            "inverse_distance",
        ):
            raise InvalidParameterError(
                f"voting must be 'uniform' or 'inverse_distance'. Received {voting!r}."
            )

    def _validate_queries(self, X):
        """
        Validate query samples against the learned feature structure.

        Verify that the classifier has been trained and that the
        query features are compatible with the training observations.

        Returns
        -------
        numpy.ndarray of shape (n_queries, n_features)
            Validated and reshaped numerical query features.
        """
        self._check_trained()

        return validate_X(
            X,
            n_features=self.n_features_,
            feature_names=self.feature_names_,
        )

    def _check_trained(self):
        """
        Verify that training observations have been stored.

        Raises
        ------
        NotTrainedError
            If the classifier has not been trained.
        """
        if self.X_train_ is None or self.y_train_ is None:
            raise NotTrainedError(
                "KNearestNeighbors must be trained before making predictions "
                "or searching for neighbours. Call train() first."
            )
