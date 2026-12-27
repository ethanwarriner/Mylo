"""Check how KNN selects neighbours, combines votes and handles training data."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mylo.classification import KNearestNeighbors
from mylo.exceptions import (
    FeatureMismatchError,
    InvalidParameterError,
    InvalidShapeError,
    NotTrainedError,
)
from mylo.metrics import accuracy_score, confusion_matrix
from mylo.preprocessing import StandardScaler


@pytest.fixture
def model():
    return KNearestNeighbors()


# Finding neighbours and voting


def test_default_prediction(model):
    """At 4, the closest labels are Dog, Cat and Cat."""
    model.train([1, 2, 5, 10], ["Cat", "Cat", "Dog", "Dog"])

    assert model.n_neighbors_ == 3
    assert model.metric_ == "euclidean"
    assert model.voting_ == "uniform"

    distances, indices = model.kneighbors([4])
    assert_allclose(distances, [[1, 2, 3]])
    assert_array_equal(indices, [[2, 1, 0]])
    assert_array_equal(model.predict([4]), ["Cat"])
    assert_allclose(model.predict_proba([4]), [[2 / 3, 1 / 3]])


def test_inverse_distance_changes_the_winner(model):
    """Dog gets weight 1. The two Cats get 1/2 + 1/3 = 5/6."""
    model.train([1, 2, 5, 10], ["Cat", "Cat", "Dog", "Dog"], voting="inverse_distance")

    assert_array_equal(model.predict([4]), ["Dog"])
    assert_allclose(model.predict_proba([4]), [[5 / 11, 6 / 11]])


def test_only_exact_matches_vote_with_inverse_distance(model):
    model.train([1, 1, 1, 2, 3], [0, 1, 0, 1, 1], k=5, voting="inverse_distance")

    with np.errstate(all="raise"):
        assert_allclose(model.predict_proba([1, 2]), [[2 / 3, 1 / 3], [0, 1]])
        assert_array_equal(model.predict([1, 2]), [0, 1])


@pytest.mark.parametrize("k, expected", [(1, "Dog"), (3, "Cat"), (5, "Dog")])
def test_changing_k_changes_the_winner(model, k, expected):
    model.train([1, 2, 3, 4, 5], ["Dog", "Cat", "Cat", "Dog", "Dog"], k=k)
    assert_array_equal(model.predict([0]), [expected])


@pytest.mark.parametrize(
    "metric, distances, indices, winner",
    [
        ("euclidean", [np.sqrt(18), 5], [0, 1], "Cat"),
        ("manhattan", [5, 6], [1, 0], "Dog"),
    ],
)
def test_distance_metric_changes_neighbor_order(
    model, metric, distances, indices, winner
):
    """With one vote each, the nearer class wins."""
    model.train([[3, 3], [0, 5], [4, 3]], ["Cat", "Dog", "Bird"], k=2, metric=metric)

    actual_distances, actual_indices = model.kneighbors([0, 0])
    assert_allclose(actual_distances, [distances])
    assert_array_equal(actual_indices, [indices])
    assert_array_equal(model.predict([0, 0]), [winner])
    assert_allclose(model.predict_proba([0, 0]), [[0, 0.5, 0.5]])


def test_manhattan_weights_are_calculated_per_query(model):
    """Distances of 1 and 3 give the closer class three quarters of the vote."""
    model.train(
        [[0, 0], [2, 2]], [0, 1], k=2, metric="manhattan", voting="inverse_distance"
    )
    queries = [[0, 1], [1, 2]]

    assert_allclose(model.predict_proba(queries), [[0.75, 0.25], [0.25, 0.75]])
    assert_array_equal(model.predict(queries), [0, 1])


def test_equal_distances_preserve_training_order(model):
    """Both 3 and -3 are equally close, but only one spot remains."""
    model.train([3, 1, -3, 2], ["Dog", "Cat", "Cat", "Dog"])

    distances, indices = model.kneighbors([0])
    assert_allclose(distances, [[1, 2, 3]])
    assert_array_equal(indices, [[1, 3, 0]])
    assert_array_equal(model.predict([0]), ["Dog"])


def test_multiclass_batch_includes_classes_with_no_votes(model):
    model.train([0, 1, 3, 8, 9], ["Cat", "Cat", "Bird", "Dog", "Dog"])

    assert_array_equal(model.classes_, ["Bird", "Cat", "Dog"])
    assert_array_equal(model.predict([0, 9]), ["Cat", "Dog"])
    assert_allclose(model.predict_proba([0, 9]), [[1 / 3, 2 / 3, 0], [1 / 3, 0, 2 / 3]])


def test_single_class(model):
    model.train([1, 2, 3], ["Bird"] * 3)
    assert_array_equal(model.predict([5]), ["Bird"])
    assert_allclose(model.predict_proba([5]), [[1]])


# Training data and retraining


def test_flat_features_and_column_targets(model):
    model.train([1, 2, 8, 9], [[0], [0], [1], [1]], k=np.int64(1))

    assert model.original_X_shape_ == (4,)
    assert model.original_y_shape_ == (4, 1)
    assert model.X_shape_ == model.X_train_.shape == (4, 1)
    assert model.y_shape_ == model.y_train_.shape == (4,)
    distances, indices = model.kneighbors([1, 9])
    assert_allclose(distances, [[0], [0]])
    assert_array_equal(indices, [[0], [3]])


def test_training_stores_independent_copies(model):
    X = np.array([[0.0], [1.0], [9.0]])
    y = np.array([1, 1, 2])
    model.train(X, y, k=1)
    assert_array_equal(X, [[0], [1], [9]])
    assert_array_equal(y, [1, 1, 2])

    X[:] = 100
    y[:] = 99
    assert_array_equal(model.X_train_, [[0], [1], [9]])
    assert_array_equal(model.y_train_, [1, 1, 2])
    assert_array_equal(model.predict([0, 9]), [1, 2])


def test_retraining_replaces_data_and_settings(model):
    model.train([0, 5, 9], [1, 2, 3])
    model.train(
        [[0, 1], [2, 3]], ["b", "a"], k=1, metric="manhattan", voting="inverse_distance"
    )

    assert (model.n_samples_, model.n_features_, model.n_classes_) == (2, 2, 2)
    assert model.n_neighbors_ == 1
    assert model.metric_ == "manhattan"
    assert model.voting_ == "inverse_distance"
    assert model.original_X_shape_ == model.X_shape_ == (2, 2)
    assert model.original_y_shape_ == model.y_shape_ == (2,)
    assert_array_equal(model.classes_, ["a", "b"])
    assert_array_equal(model.predict([0, 1]), ["b"])


def test_failed_retraining_preserves_predictions(model):
    model.train([0, 5, 9], [1, 2, 3], k=1)

    with pytest.raises(InvalidParameterError):
        model.train([[1, 2], [3, 4]], ["a", "b"], k=3)
    with pytest.raises(ValueError):
        model.train([np.nan, 1], [0, 1], k=1)

    assert model.n_features_ == model.n_neighbors_ == 1
    assert_array_equal(model.classes_, [1, 2, 3])
    assert_array_equal(model.predict([0, 9]), [1, 3])


# Input validation


def test_hyperparameters_are_keyword_only(model):
    with pytest.raises(TypeError):
        model.train([1, 2], [0, 1], 1)


@pytest.mark.parametrize(
    "k", [0, -1, 4, 1.5, "2", True, np.bool_(True), np.timedelta64(2, "D")]
)
def test_invalid_k(model, k):
    with pytest.raises(InvalidParameterError):
        model.train([1, 2, 3], [0, 0, 1], k=k)


@pytest.mark.parametrize(
    "options",
    [{"metric": "cosine"}, {"metric": None}, {"voting": "random"}, {"voting": 1}],
)
def test_invalid_configuration(model, options):
    with pytest.raises(InvalidParameterError):
        model.train([1, 2, 3], [0, 0, 1], **options)


def test_invalid_training_data(model):
    with pytest.raises(InvalidShapeError):
        model.train([[1], [2]], [0], k=1)
    with pytest.raises(ValueError):
        model.train([1, 2], ["Cat", 1], k=1)


@pytest.mark.parametrize("method", ["predict", "predict_proba", "kneighbors"])
def test_query_requirements(model, method):
    query = getattr(model, method)
    with pytest.raises(NotTrainedError):
        query([[1, 2]])

    model.train([[1, 2], [3, 4]], [0, 1], k=1)
    with pytest.raises(FeatureMismatchError):
        query([[1]])

    X = np.array([[1.0, 2.0]])
    query(X)
    assert_array_equal(X, [[1, 2]])


def test_dataframe_feature_order(model):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"height": [10, 20, 30], "weight": [1, 2, 3]})
    model.train(X, pd.Series(["a", "b", "c"]), k=1)

    assert model.feature_names_ == ("height", "weight")
    assert_array_equal(model.predict(X.iloc[:1]), ["a"])
    with pytest.raises(FeatureMismatchError):
        model.predict(X[["weight", "height"]])

    model.train([1, 2, 3], [1, 2, 3])
    assert model.feature_names_ is None


# Numerical stability and integration


@pytest.mark.parametrize("metric, factor", [("euclidean", 5), ("manhattan", 7)])
@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_extreme_representable_distances(model, metric, factor, scale):
    model.train([[3 * scale, 4 * scale], [8 * scale, 0]], [0, 1], k=1, metric=metric)
    with np.errstate(all="raise"):
        distances, indices = model.kneighbors([0, 0])
    assert_array_equal(indices, [[0]])
    assert_allclose(distances, [[factor * scale]], atol=0, rtol=1e-14)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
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
