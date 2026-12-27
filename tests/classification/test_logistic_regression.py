"""Check binary logistic regression against small, hand-computable examples."""

import numpy as np
import pytest

from mylo.classification import LogisticRegression
from mylo.exceptions import (
    FeatureMismatchError,
    InvalidParameterError,
    InvalidShapeError,
    NotTrainedError,
)

# Training and prediction


def test_one_epoch_uses_the_full_batch_and_records_the_updated_loss():
    model = LogisticRegression()
    X = [[1, 0], [0, 2], [3, 1]]
    y = [0, 1, 1]

    assert model.train(X, y, epochs=1, learning_rate=0.6) is None

    # At zero weights, errors are [0.5, -0.5, -0.5].
    # The two weight gradients are -1/3 and -1/2. The bias gradient is -1/6.
    np.testing.assert_allclose(model.coefficients_, [0.2, 0.3])
    assert model.intercept_ == pytest.approx(0.1)

    scores = np.array([0.3, 0.7, 1.0])
    p = 1 / (1 + np.exp(-scores))
    expected_loss = -np.mean([np.log(1 - p[0]), np.log(p[1]), np.log(p[2])])

    np.testing.assert_allclose(model.loss_history_, [expected_loss])
    np.testing.assert_allclose(model.predict_proba(X), np.column_stack((1 - p, p)))


def test_single_feature_learns_string_labels_and_reduces_loss():
    model = LogisticRegression()
    model.train([-2, -1, 1, 2], [["low"], ["low"], ["high"], ["high"]])

    assert model.n_features_ == 1
    assert model.learning_rate_ == 0.01
    assert len(model.loss_history_) == model.epochs_ == 1000
    assert model.loss_history_[-1] < model.loss_history_[0] < np.log(2)
    assert model.classes_.tolist() == ["high", "low"]
    assert model.predict([-3, 3]).tolist() == ["low", "high"]

    probabilities = model.predict_proba([-3, 0, 3])

    assert probabilities.shape == (3, 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert probabilities[0, 1] > probabilities[0, 0]


def test_multiple_features_and_one_flat_query():
    model = LogisticRegression()
    model.train(
        [[1, 0], [0, 1], [1, 1]], [False, False, True], learning_rate=0.5, epochs=400
    )

    assert model.n_features_ == 2
    assert model.predict_proba([1, 1]).shape == (1, 2)
    assert model.predict([1, 1]).tolist() == [True]
    assert model.predict([[1, 0], [0, 1]]).tolist() == [False, False]


# Decision thresholds and class labels


@pytest.mark.parametrize("threshold, expected", [(0, 9), (0.5, 9), (0.51, -3), (1, -3)])
def test_threshold_changes_the_label_at_equal_probabilities(threshold, expected):
    model = LogisticRegression()
    model.train([-1, 1], [-3, 9], threshold=threshold, epochs=1)

    assert model.threshold_ == threshold
    np.testing.assert_allclose(model.predict_proba([0]), [[0.5, 0.5]])
    assert model.predict([0]).tolist() == [expected]


def test_higher_threshold_can_reject_the_more_likely_class():
    model = LogisticRegression()
    model.train([-1, 1], ["no", "yes"], epochs=1, learning_rate=1, threshold=0.7)

    probability = model.predict_proba([1])[0, 1]

    assert 0.5 < probability < 0.7
    assert model.predict([1]).tolist() == ["no"]


def test_original_labels_survive_prediction_without_rounding():
    labels = [float(2**53), 2**53 + 1]

    model = LogisticRegression()
    model.train([-1, 1], labels, epochs=1)

    assert model.predict([-1, 1]).tolist() == labels


# Sigmoid and binary cross-entropy


def test_sigmoid_and_loss_remain_stable_for_extreme_scores():
    model = LogisticRegression()

    with np.errstate(all="raise"):
        np.testing.assert_allclose(model.sigmoid([-1000, 0, 1000]), [0, 0.5, 1])

        assert model.cross_entropy_loss([1, 0], [-1000, 1000], from_logits=True) == 1000
        assert model.cross_entropy_loss([1, 0], [1, 0]) == 0
        assert model.cross_entropy_loss([1, 0], [0.8, 0.2]) == pytest.approx(
            -np.log(0.8)
        )

        model.train([-1000, 1000], [0, 1], epochs=2)

        assert np.isfinite(model.loss_history_).all()
        np.testing.assert_allclose(model.predict_proba([-1000, 1000]), [[1, 0], [0, 1]])


@pytest.mark.parametrize(
    "targets, probabilities",
    [([0, 1], [0.5]), ([2], [0.5]), ([0], [np.nan]), ([1], [1.1])],
)
def test_loss_rejects_invalid_inputs(targets, probabilities):
    with pytest.raises(ValueError):
        LogisticRegression.cross_entropy_loss(targets, probabilities)


# Input and hyperparameter validation


@pytest.mark.parametrize(
    "name, value",
    [
        ("learning_rate", 0),
        ("learning_rate", np.inf),
        ("learning_rate", True),
        ("learning_rate", 10**400),
        ("epochs", 0),
        ("epochs", 2.5),
        ("epochs", True),
        ("threshold", -0.1),
        ("threshold", 1.1),
        ("threshold", np.nan),
        ("threshold", "0.5"),
    ],
)
def test_invalid_hyperparameters(name, value):
    with pytest.raises(InvalidParameterError, match=name):
        LogisticRegression().train([1, 2], [0, 1], **{name: value})


@pytest.mark.parametrize("labels", [[0, 0], ["a", "b", "c"]])
def test_training_requires_two_classes(labels):
    with pytest.raises(ValueError, match="exactly two"):
        LogisticRegression().train(np.arange(len(labels)), labels)


def test_invalid_training_data():
    model = LogisticRegression()

    with pytest.raises(InvalidShapeError):
        model.train([1, 2, 3], [0, 1])

    with pytest.raises(ValueError):
        model.train([1, np.nan], [0, 1])

    with pytest.raises(ValueError):
        model.train([1, 2], [0, "yes"])


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_prediction_requires_training_and_compatible_features(method):
    model = LogisticRegression()
    predict = getattr(model, method)

    with pytest.raises(NotTrainedError):
        predict([1])

    model.train([[0, 1], [1, 0]], [0, 1], epochs=1)

    with pytest.raises(FeatureMismatchError):
        predict([[1]])

    with pytest.raises(InvalidShapeError):
        predict([])

    with pytest.raises(ValueError):
        predict([1, np.inf])


# Retraining behaviour


def test_retraining_replaces_parameters_and_resets_defaults():
    model = LogisticRegression()
    model.train([1, 2], ["a", "b"], learning_rate=0.1, epochs=5, threshold=0.7)
    model.train([[-1, 1], [1, -1]], [0, 1], epochs=1)

    assert model.threshold_ == 0.5
    assert len(model.loss_history_) == 1
    assert model.classes_.tolist() == [0, 1]
    np.testing.assert_allclose(model.coefficients_, [0.005, -0.005])


def test_failed_retraining_preserves_the_previous_model():
    model = LogisticRegression()
    model.train([-1, 1], ["a", "b"], epochs=2)

    original = model.predict_proba([1])
    history = model.loss_history_.copy()

    with pytest.raises(ValueError, match="non-finite"):
        model.train([-1e200, 1e200], [0, 1], epochs=1)

    assert model.loss_history_ == history
    assert model.predict([1]).tolist() == ["b"]
    np.testing.assert_array_equal(model.predict_proba([1]), original)


# Numerical stability


def test_prediction_rejects_overflowing_scores():
    model = LogisticRegression()
    model.train([-10, 10], [0, 1], epochs=1, learning_rate=1)

    with pytest.raises(ValueError, match="non-finite"):
        model.predict([1e308])


# Optional pandas support


def test_named_features_must_stay_in_training_order():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"a": [-1, 1], "b": [1, -1]})

    model = LogisticRegression()
    model.train(X, [0, 1], epochs=1)

    assert model.feature_names_ == ("a", "b")

    with pytest.raises(FeatureMismatchError):
        model.predict(X[["b", "a"]])
