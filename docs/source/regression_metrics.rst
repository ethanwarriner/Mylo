Regression Metrics
==================

Imagine predicting the length of three songs in seconds.

.. code-block:: python

    actual = [180, 200, 220]
    steady = [182, 202, 222]
    uneven = [180, 200, 226]

Both models miss by two seconds on average. Would you prefer three
small errors or two perfect predictions and one six-second error?

.. list-table::
    :header-rows: 1

    * - Metric 
      - Steady 
      - Uneven 
    * - MSE 
      - 4 s²
      - 12 s²
    * - R²
      - 0.985
      - 0.955
    * - MAE
      - 2 s 
      - 2 s 
    * - RMSE 
      - 2 s
      - 3.46 s 

MAE gives both models the same score. MSE and RMSE give the six-second 
error more weight. R² compares each model with predicting the mean 
duration of these three songs, which is 200 seconds.

API reference
-------------

.. autofunction:: mylo.metrics.mean_squared_error

.. autofunction:: mylo.metrics.r2_score

.. autofunction:: mylo.metrics.mean_absolute_error

.. autofunction:: mylo.metrics.root_mean_squared_error