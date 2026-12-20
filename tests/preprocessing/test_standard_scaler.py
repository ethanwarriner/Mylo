from unittest.mock import patch

import numpy as np
import pytest

from mylo.exceptions import FeatureMismatchError, InvalidShapeError, NotTrainedError
from mylo.preprocessing import StandardScaler

# Learning and transformation


def test_learn_computes_population_statistics_per_feature():
    scaler = StandardScaler()
    scaler.learn([[0, 10], [4, 30]])

    assert scaler.n_features_ == 2
    np.testing.assert_allclose(scaler.means_, [2, 20])
    np.testing.assert_allclose(scaler.standard_deviations_, [2, 10])
    np.testing.assert_allclose(scaler.scaling_factors_, [2, 10])


def test_transform_uses_training_statistics_for_one_new_sample():
    scaler = StandardScaler()
    scaler.learn([[0, 10], [4, 30]])

    scaled = scaler.transform([6, 10])

    assert scaled.shape == (1, 2)
    np.testing.assert_allclose(scaled, [[2, -1]])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), [[6, 10]])


def test_flat_training_input_is_one_feature():
    scaler = StandardScaler()
    scaled = scaler.learn_transform([10, 20, 30])

    assert scaled.shape == (3, 1)
    np.testing.assert_allclose(scaled.mean(axis=0), [0], atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), [1])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), [[10], [20], [30]])


def test_constant_columns_are_centered_and_reversible():
    scaler = StandardScaler()
    scaled = scaler.learn_transform([[1, 0.1, 0], [2, 0.1, 0], [3, 0.1, 0]])

    np.testing.assert_array_equal(scaled[:, 1:], 0)
    np.testing.assert_array_equal(scaler.standard_deviations_[1:], [0, 0])
    np.testing.assert_array_equal(scaler.scaling_factors_[1:], [1, 1])

    new = scaler.transform([[2, 0.6, 5]])

    np.testing.assert_allclose(new, [[0, 0.5, 5]])
    np.testing.assert_allclose(scaler.inverse_transform(new), [[2, 0.6, 5]])


def test_inputs_are_unchanged():
    scaler = StandardScaler()

    X = np.array([[0.0, 10.0], [4.0, 30.0]])
    original = X.copy()

    scaled = scaler.learn_transform(X)

    np.testing.assert_array_equal(X, original)

    before_inverse = scaled.copy()
    restored = scaler.inverse_transform(scaled)

    np.testing.assert_array_equal(scaled, before_inverse)
    np.testing.assert_allclose(restored, original)


# Input validation


@pytest.mark.parametrize("method", ["learn", "learn_transform"])
def test_learning_requires_two_samples(method):
    with pytest.raises(InvalidShapeError, match="at least two"):
        getattr(StandardScaler(), method)([[1, 2]])


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_transform_requires_learning(method):
    with pytest.raises(NotTrainedError):
        getattr(StandardScaler(), method)([[1, 2]])


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_wrong_feature_count_is_rejected(method):
    scaler = StandardScaler()
    scaler.learn([[1, 2], [3, 4]])

    with pytest.raises(FeatureMismatchError):
        getattr(scaler, method)([[5], [6]])


# Relearning


def test_relearning_replaces_statistics_and_feature_names():
    pd = pytest.importorskip("pandas")

    scaler = StandardScaler()
    scaler.learn(pd.DataFrame({"Height": [160, 180], "Income": [40000, 60000]}))

    assert scaler.feature_names_ == ("Height", "Income")

    scaler.learn(np.array([[10], [30]]))

    assert scaler.n_features_ == 1
    assert scaler.feature_names_ is None

    np.testing.assert_allclose(scaler.means_, [20])
    np.testing.assert_allclose(scaler.standard_deviations_, [10])
    np.testing.assert_allclose(scaler.scaling_factors_, [10])
    np.testing.assert_allclose(scaler.transform([[40]]), [[2]])

    with pytest.raises(FeatureMismatchError):
        scaler.transform([[160, 40000]])


def test_failed_relearning_preserves_previous_statistics():
    scaler = StandardScaler()
    scaler.learn([[0, 10], [4, 30]])

    with pytest.raises(ValueError):
        scaler.learn([0, np.nan])

    assert scaler.n_features_ == 2
    np.testing.assert_allclose(scaler.transform([[6, 10]]), [[2, -1]])


# Optional pandas support


@pytest.mark.parametrize("learn_named", [True, False])
def test_mixed_inputs_follow_column_position(learn_named):
    pd = pytest.importorskip("pandas")

    train = pd.DataFrame({"a": [0, 4], "b": [10, 30]})
    sample = pd.DataFrame({"a": [6], "b": [10]})

    scaler = StandardScaler()
    scaler.learn(train if learn_named else train.to_numpy())

    X = sample.to_numpy() if learn_named else sample
    scaled = scaler.transform(X)

    np.testing.assert_allclose(scaled, [[2, -1]])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), [[6, 10]])


@pytest.mark.parametrize("method", ["learn", "transform", "inverse_transform"])
def test_duplicate_columns_are_rejected(method):
    pd = pytest.importorskip("pandas")

    scaler = StandardScaler()
    scaler.learn([[0, 10], [4, 30]])

    duplicate = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])

    with pytest.raises(FeatureMismatchError, match="unique"):
        getattr(scaler, method)(duplicate)

    np.testing.assert_allclose(scaler.transform([[6, 10]]), [[2, -1]])


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_reordered_columns_are_rejected(method):
    pd = pytest.importorskip("pandas")

    X = pd.DataFrame({"Height": [160, 180], "Income": [40000, 60000]})

    scaler = StandardScaler()
    scaler.learn(X)

    with pytest.raises(FeatureMismatchError):
        getattr(scaler, method)(X[["Income", "Height"]])


# Numerical stability


def test_large_offset_preserves_small_differences():
    scaler = StandardScaler()
    scaled = scaler.learn_transform([1e16 - 2, 1e16, 1e16 + 2])

    expected = np.sqrt(1.5)

    np.testing.assert_allclose(scaled[:, 0], [-expected, 0, expected])


def test_extreme_values_round_trip():
    scaler = StandardScaler()
    scaler.learn([1.4e308, 1.6e308])

    scaled = scaler.transform([-1.5e308])

    np.testing.assert_allclose(scaled, [[-30]])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), [[-1.5e308]])


@pytest.mark.parametrize("statistic", ["mean", "std"])
def test_non_finite_statistics_are_rejected(statistic):
    scaler = StandardScaler()
    scaler.learn([10, 20, 30])

    with patch.object(np, statistic, return_value=np.array([np.inf])):
        with pytest.raises(ValueError, match="finite feature statistics"):
            scaler.learn([1, 2, 3])

    # Verify failed relearning preserves previous statistics
    np.testing.assert_allclose(scaler.means_, [20])
    np.testing.assert_allclose(scaler.standard_deviations_, [np.sqrt(200 / 3)])


def test_unrepresentable_standardized_value():
    scaler = StandardScaler()
    scaler.learn([0.0, 1.0])

    with pytest.raises(ValueError, match="non-finite"):
        scaler.transform([1e308])


def test_unrepresentable_restored_value():
    scaler = StandardScaler()
    scaler.learn([0.0, 4.0])

    with pytest.raises(ValueError, match="non-finite"):
        scaler.inverse_transform([1e308])


def test_unrepresentable_deviation_is_rejected():
    with pytest.raises(ValueError, match="too small"):
        StandardScaler().learn([0, np.nextafter(0.0, 1.0)])
