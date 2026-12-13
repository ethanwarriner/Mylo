import warnings

import pytest

import mylo.exceptions as mle


def test_exception_hierarchy():
    exceptions = [
        mle.NotTrainedError,
        mle.InvalidShapeError,
        mle.FeatureMismatchError,
        mle.InvalidParameterError,
    ]

    assert issubclass(mle.MyloError, Exception)

    for exception in exceptions:
        assert issubclass(exception, mle.MyloError)


def test_warning_hierarchy():
    assert issubclass(mle.MyloWarning, UserWarning)
    assert issubclass(mle.ConvergenceWarning, mle.MyloWarning)


def test_not_trained_error():
    with pytest.raises(mle.NotTrainedError, match="trained"):
        raise mle.NotTrainedError("The model must be trained before prediction.")


def test_base_exception_catches_subclass():
    with pytest.raises(mle.MyloError):
        raise mle.InvalidShapeError("Expected a two-dimensional array.")


def test_convergence_warning():
    with pytest.warns(mle.ConvergenceWarning, match="converge"):
        warnings.warn(
            "The model failed to converge.", mle.ConvergenceWarning, stacklevel=1
        )


def test_base_warning_catches_subclass():
    with pytest.warns(mle.MyloWarning):
        warnings.warn(
            "The model failed to converge.", mle.ConvergenceWarning, stacklevel=1
        )
