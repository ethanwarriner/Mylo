import numpy as np
import pytest

from mylo.exceptions import InvalidParameterError, InvalidShapeError
from mylo.model_selection import train_test_split


def test_default_split_with_lists():
    X = list(range(10))
    y = list(range(10, 20))

    result = train_test_split(X, y, shuffle=False)

    assert result == (X[:8], y[:8], X[8:], y[8:])


@pytest.mark.parametrize("size", [3, 0.25, np.int64(3)])
def test_split_size_and_alignment(size):
    X = np.arange(20).reshape(10, 2)
    y = X[:, 0] + 100
    original_X, original_y = X.copy(), y.copy()

    X_train, y_train, X_test, y_test = train_test_split(
        X, y, test_size=size, random_state=42
    )

    assert X_train.shape == (7, 2)
    assert X_test.shape == (3, 2)

    np.testing.assert_array_equal(y_train, X_train[:, 0] + 100)
    np.testing.assert_array_equal(y_test, X_test[:, 0] + 100)

    np.testing.assert_array_equal(
        np.sort(np.concatenate([y_train, y_test])), original_y
    )

    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(y, original_y)


@pytest.mark.parametrize(
    ("counts", "size", "expected"),
    [
        ([2, 6, 4], 0.4, [1, 2, 2]),
        ([2, 2, 16], 3, [1, 1, 1]),
        ([2, 6, 4], 9, [1, 5, 3]),
    ],
    ids=["add-one", "remove-one", "keep-one-for-training"],
)
def test_stratified_split(counts, size, expected):
    labels = np.repeat(["bird", "cat", "dog"], counts)
    X = np.arange(len(labels))
    y = X + 100

    X_train, y_train, X_test, y_test = train_test_split(
        X, y, test_size=size, stratify=labels, random_state=42
    )

    _, test_counts = np.unique(labels[X_test], return_counts=True)

    np.testing.assert_array_equal(test_counts, expected)
    assert set(labels[X_train]) == set(labels)

    np.testing.assert_array_equal(np.sort(np.concatenate([X_train, X_test])), X)

    np.testing.assert_array_equal(y_train, X_train + 100)
    np.testing.assert_array_equal(y_test, X_test + 100)


@pytest.mark.parametrize("stratified", [False, True])
def test_reproducibility(stratified):
    """The same random seed should produce identical splits."""
    X = list(range(20))
    y = [0, 1] * 10
    labels = y if stratified else None

    first = train_test_split(X, y, stratify=labels, random_state=42)
    second = train_test_split(X, y, stratify=labels, random_state=42)

    assert first == second


@pytest.mark.parametrize(
    "size",
    [0, -1, 4, 0.99, 1.0, 1.5, True, "0.2", None],
)
def test_invalid_test_size(size):
    """Reject invalid testing proportions and sample counts."""
    with pytest.raises(InvalidParameterError):
        train_test_split([1, 2, 3, 4], [5, 6, 7, 8], test_size=size)


def test_mismatched_lengths():
    with pytest.raises(InvalidShapeError):
        train_test_split([1, 2, 3], [4, 5])


@pytest.mark.parametrize(
    ("labels", "size", "shuffle"),
    [
        ([0, 0, 0, 1], 2, True),
        ([0, 0, 1, 1], 1, True),
        ([0, 0, 1, 1], 3, True),
        ([0, 0, 1, 1], 2, False),
    ],
)
def test_impossible_stratification(labels, size, shuffle):
    with pytest.raises(InvalidParameterError):
        train_test_split(
            [1, 2, 3, 4],
            labels,
            stratify=labels,
            test_size=size,
            shuffle=shuffle,
        )


def test_pandas_alignment():
    pd = pytest.importorskip("pandas")

    X = pd.DataFrame({"x": range(6)}, index=[9, 8, 7, 6, 5, 4])
    y = pd.Series(["cat", "dog"] * 3, index=X.index)

    X_train, y_train, X_test, y_test = train_test_split(
        X, y, stratify=y, random_state=42
    )

    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)

    with pytest.raises(InvalidShapeError):
        train_test_split(X, y.iloc[::-1])
