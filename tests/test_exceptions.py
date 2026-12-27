"""Verify Mylo's exception and warning hierarchy."""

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
    assert issubclass(mle.UndefinedMetricWarning, mle.MyloWarning)
