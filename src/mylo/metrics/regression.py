import numpy as np

from mylo._validation import validate_regression_targets


def mean_absolute_error(y_true, y_pred):
    r"""
    Compute the mean absolute error (MAE) between actual and predicted values.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual target values.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted values in the same sample order.

    Returns
    -------
    float
        Average absolute error in the same units as the target.
        The best possible value is 0.0.

    Raises
    ------
    InvalidShapeError
        If either input is empty, has an invalid shape, or the sample
        counts or pandas indexes do not match.

    ValueError
        If the values cannot be converted to finite real numbers.

    Notes
    -----
    .. math::

        \mathrm{MAE} = \frac{1}{n}
        \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert

    For each of the :math:`n` samples, take the absolute difference
    between the actual value :math:`y_i` and the prediction
    :math:`\hat{y}_i`. Then average those differences.

    Examples
    --------
    >>> from mylo.metrics import mean_absolute_error
    >>> mean_absolute_error([1, 2, 3, 4], [2, 2, 5, 1])
    1.5

    Predicting one second too high and one second too low gives
    an average absolute error of one second.

    >>> mean_absolute_error([3, 5], [4, 4])
    1.0
    """
    y_true, y_pred = validate_regression_targets(y_true, y_pred)

    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred):
    r"""
    Compute the mean squared error between actual and predicted values.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual target values.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted values in the same sample order.

    Returns
    -------
    float
        Average squared error. A perfect prediction gives 0.0.

    Raises
    ------
    InvalidShapeError
        If either input is empty, has an invalid shape, or the sample
        counts or pandas indexes do not match.

    ValueError
        If the values cannot be converted to finite real numbers.

    Notes
    -----
    .. math::

        \mathrm{MSE} = \frac{1}{n}
        \sum_{i=1}^{n} (y_i - \hat{y}_i)^2

    Here, :math:`n` is the number of samples, :math:`y_i` is the actual
    value and :math:`\hat{y}_i` is the prediction for sample :math:`i`.

    Squaring prevents positive and negative errors from cancelling.
    If the target is measured in seconds, MSE is measured in seconds squared.

    Examples
    --------
    >>> from mylo.metrics import mean_squared_error
    >>> mean_squared_error([1, 2, 3, 4], [1, 2, 4, 5])
    0.5

    >>> mean_squared_error([3, 5], [4, 4])
    1.0
    """
    y_true, y_pred = validate_regression_targets(y_true, y_pred)

    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true, y_pred):
    r"""
    Compute the coefficient of determination (R²).

    The coefficient of determination measures how well predictions
    explain the variation in the actual target values relative to
    predicting their mean.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual target values.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted values in the same sample order.

    Returns
    -------
    float
        Coefficient of determination.

        - A score of 1.0 indicates perfect predictions.
        - A score of 0.0 indicates performance equivalent to
          predicting the mean of the actual target values.
        - A negative score indicates worse performance than
          predicting the mean.

    Raises
    ------
    InvalidShapeError
        If the inputs are empty, have invalid shapes, or differ
        in sample count or pandas index.

    ValueError
        If the inputs contain non-finite values, cannot be converted
        to real numbers, contain fewer than two samples, or all
        actual target values are equal.

    Notes
    -----
    The coefficient of determination is defined as

    .. math::

        R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}}

    where the residual sum of squares (RSS) is

    .. math::

        \mathrm{RSS} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2

    and the total sum of squares (TSS) is

    .. math::

        \mathrm{TSS} = \sum_{i=1}^{n}(y_i - \bar{y})^2

    Here, :math:`y_i` is the actual target value, :math:`\hat{y}_i`
    is the predicted target value, and :math:`\bar{y}` is the mean
    of the actual target values.

    The score has an upper bound of 1.0 and no finite lower bound.
    It is undefined when the actual target values are constant.

    Examples
    --------
    >>> from mylo.metrics import r2_score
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

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, 1)
        Actual target values.

    y_pred : array-like of shape (n_samples,) or (n_samples, 1)
        Predicted values in the same sample order.

    Returns
    -------
    float
        Error in the original target units. The best possible value is 0.0.

    Raises
    ------
    InvalidShapeError
        If the inputs are empty, have invalid shapes, or differ in
        sample count or pandas index.

    ValueError
        If the values cannot be converted to finite real numbers.

    Notes
    -----
    .. math::

        \mathrm{RMSE} = \sqrt{\frac{1}{n}
        \sum_{i=1}^{n}(y_i - \hat{y}_i)^2}

    Squaring gives larger errors more weight. Taking the square root
    after averaging restores the original units.

    Examples
    --------
    >>> from mylo.metrics import root_mean_squared_error
    >>> round(root_mean_squared_error([1, 2, 3, 4], [2, 2, 5, 1]), 4)
    1.8708
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
