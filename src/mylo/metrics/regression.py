import numpy as np

from mylo._validation import validate_regression_targets


def mean_absolute_error(y_true, y_pred):
    r"""
    Compute the mean absolute error (MAE).

    MAE measures the average distance between actual and predicted
    values in the original target units. Lower values are better.

    .. math::

        \mathrm{MAE} = \frac{1}{n}
        \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert

    Examples
    --------
    >>> mean_absolute_error([3, 5], [4, 4])
    1.0
    """
    y_true, y_pred = validate_regression_targets(y_true, y_pred)

    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred):
    r"""
    Compute the mean squared error (MSE).

    MSE measures the average squared difference between actual
    and predicted values. Squaring gives larger errors more weight
    and expresses the result in squared target units.

    .. math::

        \mathrm{MSE} = \frac{1}{n}
        \sum_{i=1}^{n} (y_i - \hat{y}_i)^2

    Examples
    --------
    >>> mean_squared_error([1, 2, 3, 4], [1, 2, 4, 5])
    0.5
    """
    y_true, y_pred = validate_regression_targets(y_true, y_pred)

    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true, y_pred):
    r"""
    Compute the coefficient of determination (R²).

    R² measures how well a model performs relative to predicting
    the mean of the actual target values.

    - 1.0 indicates perfect predictions.
    - 0.0 indicates performance equal to predicting the mean.
    - Negative values indicate worse performance than the mean.

    R² is undefined when the actual targets have no variation.

    .. math::

        R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}}

    Residual sum of squares:

    .. math::

        \mathrm{RSS} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2

    Total sum of squares:

    .. math::

        \mathrm{TSS} = \sum_{i=1}^{n}(y_i - \bar{y})^2

    Examples
    --------
    >>> r2_score([1, 2, 3], [1, 2, 3])
    1.0
    >>> r2_score([1, 2, 3], [2, 2, 2])
    0.0
    >>> r2_score([1, 2, 3], [2, 3, 4])
    -0.5
    """
    y_true, y_pred = validate_regression_targets(y_true, y_pred)

    if y_true.size < 2:
        raise ValueError("R^2 requires at least two samples.")

    if np.all(y_true == y_true[0]):
        raise ValueError("R^2 is undefined when all actual targets are equal.")

    true_mean = np.mean(y_true)

    rss = np.sum((y_true - y_pred) ** 2)
    tss = np.sum((y_true - true_mean) ** 2)

    r2 = 1 - (rss / tss)

    return float(r2)


def root_mean_squared_error(y_true, y_pred):
    r"""
    Compute the root mean squared error (RMSE).

    RMSE gives larger errors more weight while expressing the
    result in the original target units. Lower values are better.

    .. math::

        \mathrm{RMSE} = \sqrt{\frac{1}{n}
        \sum_{i=1}^{n}(y_i - \hat{y}_i)^2}

    Examples
    --------
    >>> round(root_mean_squared_error([1, 2, 3, 4], [2, 2, 5, 1]), 4)
    1.8708
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
