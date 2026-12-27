"""Check the training summary and shape walkthrough for KNN."""

from copy import deepcopy

import numpy as np
import pytest

from mylo.classification import KNearestNeighbors
from mylo.exceptions import (
    FeatureMismatchError,
    InvalidParameterError,
    InvalidShapeError,
    NotTrainedError,
)


@pytest.fixture
def trained_model():
    """Use distinct counts for samples (6), features (2), classes (3) and k (4)."""
    model = KNearestNeighbors()
    X = np.arange(12).reshape(6, 2)
    model.train(X, ["Dog", "Cat", "Bird", "Cat", "Dog", "Cat"], k=4)
    return model


def _output_lines(capsys):
    """Ignore spacing used to align columns while keeping each row intact."""
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


def test_inspection_requires_training(capsys):
    model = KNearestNeighbors()
    with pytest.raises(NotTrainedError):
        model.summary()
    with pytest.raises(NotTrainedError):
        model.show_shapes()
    assert capsys.readouterr().out == ""


# Training summary


def test_summary_before_first_prediction(trained_model, capsys):
    assert trained_model.summary() is None
    lines = _output_lines(capsys)

    assert "K-Nearest Neighbors - Summary" in lines
    assert "Training samples 6" in lines
    assert "Input features 2" in lines
    assert "Unique classes 3" in lines
    assert "Neighbors (k) 4" in lines
    assert "Distance metric Euclidean" in lines
    assert "Voting strategy Uniform" in lines
    assert "x1" in lines and "x2" in lines
    assert "Instance-based learning" in lines

    start = lines.index("Class Samples Percentage") + 1
    assert lines[start : start + 3] == [
        "Bird 1 16.67%",
        "Cat 3 50.00%",
        "Dog 2 33.33%",
    ]
    assert "Total 6 100.00%" in lines


def test_summary_groups_extra_classes_without_losing_samples(capsys):
    model = KNearestNeighbors()
    model.train(np.zeros((24, 22)), np.arange(24))
    model.summary()
    lines = _output_lines(capsys)

    assert "x20" in lines and "x21" not in lines
    assert "Features omitted: 2" in lines
    assert "19 1 4.17%" in lines
    assert "20 1 4.17%" not in lines
    assert "(Remaining classes) 4 16.67%" in lines
    assert "Total 24 100.00%" in lines


# Shape inspection


def test_show_shapes_defaults_to_training_data(trained_model, capsys):
    assert trained_model.show_shapes() is None
    lines = _output_lines(capsys)

    assert "K-Nearest Neighbors - Shapes" in lines
    assert "Training Data" in lines
    assert "6 samples with 2 features per sample" in lines
    assert "Features (X) (6, 2) (unchanged)" in lines
    assert "Targets (y) (6,) (unchanged)" in lines
    assert "Unique classes (3,)" in lines
    assert "Prediction Data" not in lines
    assert "Prediction Math" not in " ".join(lines)


def test_flat_input_for_one_feature_means_several_samples(capsys):
    model = KNearestNeighbors()
    model.train([1, 2, 3, 4], [[0], [0], [1], [1]])
    model.show_shapes([5, 6, 7])
    lines = _output_lines(capsys)

    assert "Features (X) (4,) → (4, 1)" in lines
    assert "Targets (y) (4, 1) → (4,)" in lines
    assert "Prediction Data" in lines
    assert "3 samples with 1 feature per sample" in lines
    assert "Features (X) (3,) → (3, 1)" in lines
    assert "Predictions (3,) (one per sample)" in lines
    assert "Probabilities (3, 2) (one per class per sample)" in lines
    assert "Prediction Math" not in " ".join(lines)


def test_flat_input_for_two_features_means_one_sample(trained_model, capsys):
    trained_model.show_shapes([8, 9])
    lines = _output_lines(capsys)

    assert "1 sample with 2 features per sample" in lines
    assert "Features (X) (2,) → (1, 2)" in lines
    assert "Predictions (1,) (one per sample)" in lines
    assert "Probabilities (1, 3) (one per class per sample)" in lines


def test_prediction_math_matches_actual_outputs(trained_model, capsys):
    queries = np.arange(10).reshape(5, 2)
    trained_model.show_shapes(queries, show_math=True)
    lines = _output_lines(capsys)

    assert "Features (X) (5, 2) (unchanged)" in lines
    assert "Predictions (5,) (one per sample)" in lines
    assert "Probabilities (5, 3) (one per class per sample)" in lines
    assert "Prediction Math (prediction data)" in lines
    assert "Step 1 - Calculate Euclidean distances" in lines
    assert "Training features (6, 2)" in lines
    assert "One query (2,)" in lines
    assert "Feature differences (6, 2)" in lines
    assert "Distances (6,) (one per training sample)" in lines
    assert "Step 2 - Select nearest neighbors (k = 4)" in lines
    assert "Neighbor distances (4,)" in lines
    assert "Neighbor indices (4,)" in lines
    assert "Neighbor labels (4,)" in lines
    assert "Voting strategy Uniform" in lines
    assert "Neighbor weights (4,)" in lines
    assert "Class probabilities (3,) (one per class)" in lines
    assert "Predicted label scalar" in lines

    distances, indices = trained_model.kneighbors(queries)
    assert f"Neighbor distances {distances.shape}" in lines
    assert f"Neighbor indices {indices.shape}" in lines
    assert f"Class probabilities {trained_model.predict_proba(queries).shape}" in lines
    assert f"Predictions {trained_model.predict(queries).shape}" in lines


def test_math_without_queries_uses_training_dimensions(trained_model, capsys):
    trained_model.show_shapes(show_math=np.bool_(True))
    lines = _output_lines(capsys)

    assert "Prediction Data" not in lines
    assert "Prediction Math (training data as queries)" in lines
    assert "Neighbor distances (6, 4)" in lines
    assert "Neighbor indices (6, 4)" in lines
    assert "Class probabilities (6, 3)" in lines
    assert "Predictions (6,)" in lines


def test_show_shapes_skips_neighbor_search(trained_model, monkeypatch):
    def unexpected_search(*args, **kwargs):
        pytest.fail("Inspecting shapes should not calculate neighbours")

    # All three prediction methods use this one search.
    monkeypatch.setattr(trained_model, "_find_neighbors", unexpected_search)
    trained_model.show_shapes([[1, 2]], show_math=True)
    trained_model.show_shapes(show_math=True)


# Behaviour shared by both reports


def test_retraining_updates_both_reports(trained_model, capsys):
    trained_model.train(
        [1, 2, 3, 4],
        [20, 10, 20, 20],
        k=1,
        metric="manhattan",
        voting="inverse_distance",
    )
    trained_model.summary()
    summary = _output_lines(capsys)
    assert "Unique classes 2" in summary
    assert "Neighbors (k) 1" in summary
    assert "Distance metric Manhattan" in summary
    assert "Voting strategy Inverse Distance" in summary
    assert "10 1 25.00%" in summary
    assert "20 3 75.00%" in summary
    assert "Cat" not in " ".join(summary)

    trained_model.show_shapes([5, 6], show_math=True)
    shapes = _output_lines(capsys)
    assert "Training features (4, 1)" in shapes
    assert "Unique classes (2,)" in shapes
    assert "Step 1 - Calculate Manhattan distances" in shapes
    assert "Voting strategy Inverse Distance" in shapes
    assert "Neighbor distances (2, 1)" in shapes
    assert "Class probabilities (2, 2)" in shapes


def test_named_features_follow_training_order(capsys):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"Weight": [4, 6, 1], "Height": [25, 35, 12]})
    model = KNearestNeighbors()
    model.train(X, ["Cat", "Dog", "Bird"])

    model.summary()
    lines = _output_lines(capsys)
    assert "x1 Weight" in lines and "x2 Height" in lines

    model.show_shapes(X.iloc[:1])
    assert "Features (X) (1, 2) (unchanged)" in _output_lines(capsys)
    with pytest.raises(FeatureMismatchError):
        model.show_shapes(X[["Height", "Weight"]])
    assert capsys.readouterr().out == ""


def test_inspection_preserves_model_and_input():
    model = KNearestNeighbors()
    model.train([0.5, 2, 4], ["Cat", "Dog", "Dog"], voting="inverse_distance")
    # Only the second query matches a training example exactly.
    queries = np.array([[0.0], [2.0]])
    original = queries.copy()
    state = deepcopy(vars(model))
    predictions = model.predict(queries)
    probabilities = model.predict_proba(queries)

    model.summary()
    np.testing.assert_equal(vars(model), state)
    model.show_shapes(queries, show_math=True)
    np.testing.assert_equal(vars(model), state)
    np.testing.assert_array_equal(queries, original)
    np.testing.assert_array_equal(model.predict(queries), predictions)
    np.testing.assert_allclose(model.predict_proba(queries), probabilities)


# Invalid inputs must not print a partial report.


@pytest.mark.parametrize("value", [0, 1, None, "True"])
def test_show_math_requires_a_boolean(trained_model, capsys, value):
    with pytest.raises(InvalidParameterError):
        trained_model.show_shapes(show_math=value)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "queries, error",
    [
        ([], InvalidShapeError),
        ([[1, 2, 3]], FeatureMismatchError),
        ([[1, np.nan]], ValueError),
    ],
)
def test_invalid_queries(trained_model, capsys, queries, error):
    with pytest.raises(error):
        trained_model.show_shapes(queries, show_math=True)
    assert capsys.readouterr().out == ""


# Prediction explanations


@pytest.mark.parametrize(
    "voting, winner, cat_weight",
    [("uniform", "Cat", "1"), ("inverse_distance", "Dog", "0.5")],
)
def test_explanation_matches_prediction_and_probabilities(
    capsys, voting, winner, cat_weight
):
    model = KNearestNeighbors()
    model.train([1, 2, 5, 10], ["Cat", "Cat", "Dog", "Dog"], voting=voting)
    state = deepcopy(vars(model))

    assert model.explain([10, 4], sample_index=1) is None
    lines = _output_lines(capsys)
    np.testing.assert_equal(vars(model), state)

    assert "Sample 1 [4.0]" in lines
    assert "Training index Distance Weight Class and training features" in lines
    assert "2 1 1 Dog [5.0]" in lines
    assert f"1 2 {cat_weight} Cat [2.0]" in lines
    assert "Dog 1 = 1" in lines
    if voting == "uniform":
        assert "Cat 1 + 1 = 2" in lines
        assert "Total weight = 3" in lines
    else:
        assert "Cat 0.5 + 0.333333 = 0.833333" in lines
        assert "Total weight = 1.833333" in lines
        assert "Cat 0.833333 / 1.833333 = 0.454545" in lines
        assert "Dog 1 / 1.833333 = 0.545455" in lines

    assert f"Final prediction {winner}" in lines
    assert model.predict([4])[0] == winner

    probability_lines = lines[lines.index("Class probabilities") + 1 :]
    for label, probability in zip(
        model.classes_, model.predict_proba([4])[0], strict=True
    ):
        assert any(
            line.startswith(f"{label} ") and line.endswith(f"= {probability:.6g}")
            for line in probability_lines
        )


def test_explain_exact_matches_and_tied_classes(capsys):
    model = KNearestNeighbors()
    model.train([1, 1, 2], ["Dog", "Cat", "Bird"], voting="inverse_distance")

    model.explain([1])
    lines = _output_lines(capsys)
    assert "2 1 0 Bird [2.0]" in lines
    assert "Bird 0 / 2 = 0" in lines
    assert "Cat 1 / 2 = 0.5" in lines
    assert "Dog 1 / 2 = 0.5" in lines
    assert "The vote is tied." in " ".join(lines)
    assert "Final prediction Dog" in lines


def test_explain_shows_zero_for_a_class_without_neighbours(capsys):
    model = KNearestNeighbors()
    model.train([1, 2, 10], ["Cat", "Cat", "Dog"], k=2)

    model.explain([1])
    lines = _output_lines(capsys)

    assert "Cat 1 + 1 = 2" in lines
    assert "Dog 0 = 0" in lines
    assert "Dog 0 / 2 = 0" in lines


def test_explain_requires_training_and_matching_features(capsys):
    model = KNearestNeighbors()
    with pytest.raises(NotTrainedError):
        model.explain([1])

    model.train([[1, 2], [3, 4]], [0, 1], k=1)
    with pytest.raises(FeatureMismatchError):
        model.explain([[1]])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("index", [-1, 2, 0.5, True, np.timedelta64(1, "D")])
def test_explain_rejects_invalid_sample_index(trained_model, capsys, index):
    with pytest.raises(InvalidParameterError, match="sample_index"):
        trained_model.explain([[1, 2], [3, 4]], sample_index=index)
    assert capsys.readouterr().out == ""
