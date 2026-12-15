Linear Regression
=================

Linear regression is a supervised learning algorithm used to
predict continuous numerical values.

Examples include predicting house prices, estimating travel times
and forecasting electricity consumption.

Simple Linear Regression
------------------------

When a model has one input feature, its prediction function is

.. math::

   \hat{y} = wx + b

where:

- :math:`x` is the input feature.
- :math:`w` is the slope.
- :math:`b` is the intercept.
- :math:`\hat{y}` is the predicted value.

Consider the following dataset.

.. list-table::
   :header-rows: 1

   * - Input
     - Target
   * - 1
     - 3
   * - 2
     - 5
   * - 3
     - 7
   * - 4
     - 9

The relationship between the input and target is

.. math::

   y = 2x + 1

Training a Model
----------------

.. code-block:: python

   from mylo.regression import LinearRegression

   X = [1, 2, 3, 4]
   y = [3, 5, 7, 9]

   model = LinearRegression()
   model.train(X, y)

   print(model.coefficients_)
   print(model.intercept_)

The model learns a slope of approximately 2 and an intercept
of approximately 1.

Making Predictions
------------------

.. code-block:: python

   predictions = model.predict([5, 6, 7])

   print(predictions)

Expected output:

.. code-block:: text

   [11. 13. 15.]

Multiple Linear Regression
--------------------------

Linear regression can also learn relationships involving
multiple input features.

.. math::

   \hat{y} = w_1x_1 + w_2x_2 + \cdots + w_dx_d + b

Each coefficient describes the change in the prediction
associated with a one-unit increase in its corresponding
feature, holding all other features constant.

.. code-block:: python

   X = [
       [0, 0],
       [1, 0],
       [0, 1],
       [1, 1],
       [2, 1],
   ]

   y = [5, 7, 2, 4, 6]

   model = LinearRegression()
   model.train(X, y)

   predictions = model.predict([[1, 3], [4, 0]])

The learned relationship is approximately

.. math::

   \hat{y} = 2x_1 - 3x_2 + 5

Ordinary Least Squares
----------------------

Real-world data rarely follows a perfectly straight line.

Ordinary least squares finds the parameters that minimize
the sum of squared differences between actual and predicted
target values.

.. math::

   \mathrm{RSS} = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2

The difference between an actual value and its prediction
is called a residual.

.. math::

   e_i = y_i-\hat{y}_i

Squaring the residuals prevents positive and negative errors
from cancelling and gives greater influence to larger errors.

Why Add a Column of Ones?
-------------------------

The intercept is a constant added to every prediction.

By appending a column of ones to the feature matrix, we can
estimate the intercept and feature coefficients together.

.. math::

   \begin{bmatrix}
   1 & 1 \\
   2 & 1 \\
   3 & 1 \\
   4 & 1
   \end{bmatrix}
   \begin{bmatrix}
   2 \\
   1
   \end{bmatrix}
   =
   \begin{bmatrix}
   3 \\
   5 \\
   7 \\
   9
   \end{bmatrix}

The final parameter corresponds to the intercept because
the column of ones appears last.

Limitations
-----------

- Linear regression assumes a linear relationship between
  the supplied features and the predicted target.
- Large outliers can strongly influence the fitted model.
- Perfectly dependent features can prevent coefficients
  from being uniquely determined.
- Predictions outside the observed training range may
  be unreliable.

API Reference
-------------

.. autoclass:: mylo.regression.LinearRegression
   :members: train, predict