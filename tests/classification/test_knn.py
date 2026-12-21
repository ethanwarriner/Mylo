"""Public API and numerical tests for Mylo's nearest-neighbour classifier."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import mylo
from mylo.classification import KNearestNeighbors
from mylo.exceptions import (
    FeatureMismatchError,
    InvalidParameterError,
    InvalidShapeError,
    NotTrainedError,
)
from mylo.metrics import accuracy_score, confusion_matrix
from mylo.preprocessing import StandardScaler

QUERY_METHODS = ("predict", "predict_proba", "kneighbors")
METRICS = ("euclidean", "manhattan")
VOTING = ("uniform", "inverse_distance")


@pytest.fixture
def model():
    return KNearestNeighbors()


def test_public_import():
    assert mylo.classification.KNearestNeighbors is KNearestNeighbors


def test_python_list_training_and_defaults(model):
    model.train([[1], [2], [3], [8], [9], [10]], [0, 0, 0, 1, 1, 1])
    assert_array_equal(model.predict([[2], [9]]), [0, 1])
    assert_allclose(model.predict_proba([[2], [9]]), [[1, 0], [0, 1]])
    assert (model.n_samples_, model.n_features_, model.n_classes_) == (6, 1, 2)
    assert (model.n_neighbors_, model.metric_, model.voting_) == (
        3,
        "euclidean",
        "uniform",
    )
    assert model.feature_names_ is None


def test_flat_features_and_column_targets(model):
    model.train([1, 2, 8, 9], [[0], [0], [1], [1]], k=np.int64(1))
    assert model.original_X_shape_ == (4,)
    assert model.original_y_shape_ == (4, 1)
    assert model.X_shape_ == model.X_train_.shape == (4, 1)
    assert model.y_shape_ == model.y_train_.shape == (4,)
    assert_array_equal(model.predict([1, 9]), [0, 1])
    distances, indices = model.kneighbors([1, 9])
    assert_allclose(distances, [[0], [0]])
    assert_array_equal(indices, [[0], [3]])


def test_multiclass_probabilities_include_absent_classes(model):
    model.train(
        [
            [4.5, 25],
            [6, 35],
            [3.5, 22],
            [0.3, 12],
            [0.5, 15],
            [8, 42],
            [4, 24],
            [0.4, 14],
            [7, 38],
        ],
        ["Cat", "Dog", "Cat", "Bird", "Bird", "Dog", "Cat", "Bird", "Dog"],
    )
    queries = [[5, 29], [0.4, 13], [7, 39]]
    assert_array_equal(model.classes_, ["Bird", "Cat", "Dog"])
    assert_array_equal(model.predict(queries), ["Cat", "Bird", "Dog"])
    assert_allclose(
        model.predict_proba(queries), [[0, 2 / 3, 1 / 3], [1, 0, 0], [0, 0, 1]]
    )
    distances, indices = model.kneighbors(queries[:2])
    assert_array_equal(indices, [[0, 6, 1], [7, 3, 4]])
    assert_allclose(distances, np.sqrt([[16.25, 26, 37], [1, 1.01, 4.01]]))


@pytest.mark.parametrize(
    "metric, distances, indices, prediction",
    [
        ("euclidean", [np.sqrt(18), 5], [0, 1], "Cat"),
        ("manhattan", [5, 6], [1, 0], "Dog"),
    ],
)
def test_single_query_metric_and_neighbor_order(
    model, metric, distances, indices, prediction
):
    model.train([[3, 3], [0, 5], [4, 3]], ["Cat", "Dog", "Bird"], k=2, metric=metric)
    actual_distances, actual_indices = model.kneighbors([0, 0])
    assert_allclose(actual_distances, [distances])
    assert_array_equal(actual_indices, [indices])
    assert_array_equal(model.predict([0, 0]), [prediction])
    assert model.predict_proba([0, 0]).shape == (1, 3)


@pytest.mark.parametrize("k, expected", [(1, "Dog"), (3, "Cat"), (5, "Dog")])
def test_changing_k_changes_winner(model, k, expected):
    model.train([5, 0, 3, 8, 10], ["Cat", "Dog", "Cat", "Dog", "Dog"], k=k)
    assert_array_equal(model.predict([1]), [expected])


@pytest.mark.parametrize(
    "voting, prediction, probabilities",
    [
        ("uniform", "Dog", [1 / 3, 2 / 3]),
        ("inverse_distance", "Cat", [8 / 11, 3 / 11]),
    ],
)
def test_manual_vote_calculation(model, voting, prediction, probabilities):
    # At zero the inverse distances are 2, 1/2 and 1/4.
    model.train([0.5, 2, 4], ["Cat", "Dog", "Dog"], voting=voting)
    assert_array_equal(model.predict([0]), [prediction])
    assert_allclose(model.predict_proba([0]), [probabilities])


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("voting", VOTING)
def test_predicted_class_has_maximum_probability(model, metric, voting):
    model.train(
        [[0, 0], [1, 2], [3, 1], [5, 7], [2, 6]],
        [30, 20, 10, 10, 30],
        metric=metric,
        voting=voting,
    )
    queries = [[2, 2], [0, 0], [1, 5], [4, 7]]
    predictions = model.predict(queries)
    probabilities = model.predict_proba(queries)
    assert predictions.shape == (4,)
    assert probabilities.shape == (4, 3)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert_allclose(probabilities.sum(axis=1), 1)
    # Several labels may share the maximum. The nearest tied class wins.
    for label, row in zip(predictions, probabilities, strict=True):
        assert label in model.classes_[row == row.max()]


def test_vote_ties_choose_nearest_tied_class(model):
    model.train([1, 4, 8, 9], [20, 20, 10, 10], k=4)
    assert_allclose(model.predict_proba([0, 10]), [[0.5, 0.5], [0.5, 0.5]])
    assert_array_equal(model.predict([0, 10]), [20, 10])


@pytest.mark.parametrize("metric", METRICS)
def test_distance_tie_at_k_preserves_training_order(model, metric):
    model.train([3, 1, -3, 2], ["Dog", "Cat", "Cat", "Dog"], metric=metric)
    distances, indices = model.kneighbors([0])
    assert_allclose(distances, [[1, 2, 3]])
    assert_array_equal(indices, [[1, 3, 0]])
    assert_array_equal(model.predict([0]), ["Dog"])


def test_only_exact_matches_vote_with_inverse_distance(model):
    model.train(
        [1, 1, 1, 2, 3],
        ["Cat", "Dog", "Cat", "Dog", "Dog"],
        k=5,
        voting="inverse_distance",
    )
    with np.errstate(all="raise"):
        assert_allclose(model.predict_proba([1, 2]), [[2 / 3, 1 / 3], [0, 1]])
        assert_array_equal(model.predict([1, 2]), ["Cat", "Dog"])


def test_single_class(model):
    model.train([1, 2, 3], ["Bird"] * 3)
    assert_array_equal(model.predict([5]), ["Bird"])
    assert_allclose(model.predict_proba([5]), [[1]])


def test_training_and_queries_preserve_inputs_and_store_copies(model):
    X = np.array([[0.0], [1.0], [9.0]])
    y = np.array([1, 1, 2])
    queries = np.array([[0.0], [9.0]])
    originals = [array.copy() for array in (X, y, queries)]
    model.train(X, y, k=1)
    for method in QUERY_METHODS:
        getattr(model, method)(queries)
    for array, original in zip((X, y, queries), originals, strict=True):
        assert_array_equal(array, original)
    X[:] = 100
    y[:] = 99
    assert_array_equal(model.X_train_, originals[0])
    assert_array_equal(model.y_train_, originals[1])
    assert_array_equal(model.predict(queries), [1, 2])


def test_retraining_replaces_previous_state(model):
    model.train([0, 5, 9], [1, 2, 3])
    model.train(
        [[0, 1], [2, 3]], ["b", "a"], k=1, metric="manhattan", voting="inverse_distance"
    )
    assert (model.n_samples_, model.n_features_, model.n_classes_) == (2, 2, 2)
    assert (model.n_neighbors_, model.metric_, model.voting_) == (
        1,
        "manhattan",
        "inverse_distance",
    )
    assert model.original_X_shape_ == model.X_shape_ == (2, 2)
    assert model.original_y_shape_ == model.y_shape_ == (2,)
    assert_array_equal(model.classes_, ["a", "b"])
    assert_array_equal(model.predict([0, 1]), ["b"])


def test_failed_retraining_preserves_previous_state(model):
    model.train([0, 5, 9], [1, 2, 3], k=1)
    with pytest.raises(InvalidParameterError):
        model.train([[1, 2], [3, 4]], ["a", "b"], k=3)
    with pytest.raises(ValueError):
        model.train([np.nan, 1], [0, 1], k=1)
    assert model.n_features_ == model.n_neighbors_ == 1
    assert_array_equal(model.classes_, [1, 2, 3])
    assert_array_equal(model.predict([0, 9]), [1, 3])


@pytest.mark.parametrize("method", QUERY_METHODS)
def test_query_before_training(model, method):
    with pytest.raises(NotTrainedError):
        getattr(model, method)([[1]])


@pytest.mark.parametrize(
    "k", [0, -1, 4, 1.5, "2", None, True, np.bool_(True), np.timedelta64(2, "D")]
)
def test_invalid_k(model, k):
    with pytest.raises(InvalidParameterError):
        model.train([1, 2, 3], [0, 0, 1], k=k)


@pytest.mark.parametrize(
    "options",
    [
        {"metric": "cosine"},
        {"metric": None},
        {"voting": "random"},
        {"voting": 1},
    ],
)
def test_invalid_configuration(model, options):
    with pytest.raises(InvalidParameterError):
        model.train([1, 2, 3], [0, 0, 1], **options)


@pytest.mark.parametrize(
    "X, y, error",
    [
        ([], [], InvalidShapeError),
        ([0, 1, 2], [0, 1], InvalidShapeError),
        ([[1], [2]], [[1, 2], [3, 4]], InvalidShapeError),
        ([1, np.nan], [0, 1], ValueError),
        ([1, 2], [0, np.inf], ValueError),
        ([1, 2], ["cat", 1], ValueError),
    ],
)
def test_invalid_training_data(model, X, y, error):
    with pytest.raises(error):
        model.train(X, y, k=1)


@pytest.mark.parametrize("method", QUERY_METHODS)
@pytest.mark.parametrize(
    "query, error",
    [
        ([[1]], FeatureMismatchError),
        ([[1, 2, 3]], FeatureMismatchError),
        ([], InvalidShapeError),
        ([[1, np.nan]], ValueError),
        ([[np.inf, 1]], ValueError),
    ],
)
def test_invalid_queries(model, method, query, error):
    model.train([[1, 2], [3, 4]], [0, 1], k=1)
    with pytest.raises(error):
        getattr(model, method)(query)


@pytest.mark.parametrize("method", QUERY_METHODS)
def test_dataframe_feature_order(model, method):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"height": [10, 20, 30], "weight": [1, 2, 3]})
    model.train(X, pd.Series(["a", "b", "c"]), k=1)
    assert model.feature_names_ == ("height", "weight")
    assert_array_equal(model.predict(X.iloc[:1]), ["a"])
    with pytest.raises(FeatureMismatchError):
        getattr(model, method)(X[["weight", "height"]])
    model.train([1, 2, 3], [1, 2, 3])
    assert model.feature_names_ is None


@pytest.mark.parametrize("metric, factor", [("euclidean", 5), ("manhattan", 7)])
@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_extreme_representable_distances(model, metric, factor, scale):
    model.train([[3 * scale, 4 * scale], [8 * scale, 0]], [0, 1], k=1, metric=metric)
    with np.errstate(all="raise"):
        distances, indices = model.kneighbors([0, 0])
    assert_array_equal(indices, [[0]])
    assert_allclose(distances, [[factor * scale]], atol=0, rtol=1e-14)


@pytest.mark.parametrize("metric", METRICS)
def test_overflow_only_matters_for_selected_neighbors(model, metric):
    X = [-1.7e308, 1.7e308]
    with np.errstate(all="raise"):
        model.train(X, [0, 1], k=1, metric=metric)
        assert_array_equal(model.predict([1.6e308]), [1])
        model.train(X, [0, 1], k=2, metric=metric)
        with pytest.raises(ValueError):
            model.kneighbors([1.6e308])


def test_extreme_inverse_distance_weights(model):
    model.train([1e-200, 1e200], [0, 1], k=2, voting="inverse_distance")
    with np.errstate(all="raise"):
        assert_allclose(model.predict_proba([0]), [[1, 0]])
    tiny = np.nextafter(1e-308, 1.0)
    model.train([tiny, tiny, 1.0], [0, 0, 1], voting="inverse_distance")
    with np.errstate(all="raise"):
        row = model.predict_proba([0])[0]
    assert 0 < row[1] < tiny
    assert_allclose(row.sum(), 1)


def test_scaler_and_metrics_integration(model):
    scaler = StandardScaler()
    X = scaler.learn_transform([[1, 100], [2, 200], [8, 800], [9, 900]])
    model.train(X, [0, 0, 1, 1], k=1)
    predictions = model.predict(scaler.transform([[1.5, 150], [8.5, 850]]))
    assert accuracy_score([0, 1], predictions) == 1.0
    assert_array_equal(confusion_matrix([0, 1], predictions), [[1, 0], [0, 1]])
