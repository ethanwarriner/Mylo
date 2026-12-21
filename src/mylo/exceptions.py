"""Custom exceptions and warnings for Mylo."""


class MyloError(Exception):
    """The base class for all Mylo-related exceptions."""


class NotTrainedError(MyloError):
    """Raised when an operation requires a trained model."""


class InvalidShapeError(MyloError):
    """Raised when input dimensions are invalid."""


class FeatureMismatchError(MyloError):
    """Raised when the prediction features are incompatible."""


class InvalidParameterError(MyloError):
    """Raised when one or more hyperparameters are invalid."""


class MyloWarning(UserWarning):
    """The base class for all Mylo-related warnings."""


class ConvergenceWarning(MyloWarning):
    """Issued when a model fails to satisfy its convergence criterion."""


class UndefinedMetricWarning(MyloWarning):
    """Issued when a metric cannot be mathematically defined."""
