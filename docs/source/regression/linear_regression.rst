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

Gradient Descent
----------------

Gradient descent is an iterative optimization algorithm that
adjusts model parameters to minimize a loss function.

Mylo implements full-batch gradient descent, meaning that every
training sample contributes to each parameter update.

The objective is to minimize the mean squared error.

.. math::

   J(\mathbf{w}, b) =
   \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2

Initialization
~~~~~~~~~~~~~~

All coefficients and the intercept are initialized to zero.

.. math::

   \mathbf{w} = \mathbf{0}, \qquad b = 0

Initially, the model predicts zero for every sample.

Calculating Gradients
~~~~~~~~~~~~~~~~~~~~~

The prediction error is defined as

.. math::

   \mathbf{e} = \hat{\mathbf{y}}-\mathbf{y}

The gradient with respect to the coefficients is

.. math::

   \nabla_{\mathbf{w}}J =
   \frac{2}{n}X^T\mathbf{e}

The gradient with respect to the intercept is

.. math::

   \frac{\partial J}{\partial b} =
   \frac{2}{n}\sum_{i=1}^{n}e_i

These gradients describe how the loss changes as each
parameter changes.

Updating Parameters
~~~~~~~~~~~~~~~~~~~

The parameters are updated by moving in the opposite
direction of their respective gradients.

.. math::

   \mathbf{w} \leftarrow
   \mathbf{w}-\alpha\nabla_{\mathbf{w}}J

.. math::

   b \leftarrow
   b-\alpha\frac{\partial J}{\partial b}

where :math:`\alpha` is the learning rate.

Learning Rate
~~~~~~~~~~~~~

The learning rate controls the size of each parameter update.

- A small learning rate may require more epochs to converge.
- An appropriate learning rate can produce efficient convergence.
- An excessively large learning rate may cause divergence.

The appropriate learning rate depends on the dataset and
the scale of its features.

Epochs
~~~~~~

An epoch represents one complete pass through the training
dataset.

Mylo performs one parameter update per epoch and records
the mean squared error after each update.

Worked Example
--------------

Consider the following training data.

.. math::

   X =
   \begin{bmatrix}
   1 \\
   2
   \end{bmatrix},
   \qquad
   \mathbf{y} =
   \begin{bmatrix}
   3 \\
   5
   \end{bmatrix}

Assume a learning rate of 0.1 and initial parameters of zero.

Step 1: Calculate Predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   \hat{\mathbf{y}} =
   \begin{bmatrix}
   0 \\
   0
   \end{bmatrix}

Step 2: Calculate Errors
~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   \mathbf{e} =
   \begin{bmatrix}
   -3 \\
   -5
   \end{bmatrix}

Step 3: Calculate Gradients
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   \frac{\partial J}{\partial w}
   = \frac{2}{2}(1(-3)+2(-5))
   = -13

.. math::

   \frac{\partial J}{\partial b}
   = \frac{2}{2}(-3-5)
   = -8

Step 4: Update Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   w = 0-0.1(-13)=1.3

.. math::

   b = 0-0.1(-8)=0.8

Step 5: Calculate Updated Predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   \hat{\mathbf{y}} =
   \begin{bmatrix}
   2.1 \\
   3.4
   \end{bmatrix}

Step 6: Calculate Loss
~~~~~~~~~~~~~~~~~~~~~~

.. math::

   J = \frac{(2.1-3)^2+(3.4-5)^2}{2}

.. math::

   J = 1.685

The initial mean squared error was 17. After a single parameter
update, the error decreased to 1.685.

Implementation
~~~~~~~~~~~~~~

.. code-block:: python

   from mylo.regression import LinearRegression

   model = LinearRegression()

   model.train(
       [1, 2],
       [3, 5],
       solver="gradient_descent",
       learning_rate=0.1,
       epochs=1,
   )

   print(model.coefficients_)
   print(model.intercept_)
   print(model.loss_history_)

Approximate output:

.. code-block:: text

   [1.3]
   0.8
   [1.685]

Monitoring Convergence
----------------------

Mylo records the mean squared error after every gradient
descent update through the ``loss_history_`` attribute.

.. code-block:: python

   X = [1, 2, 3, 4, 5]
   y = [3, 5, 7, 9, 11]

   model = LinearRegression()

   model.train(
       X,
       y,
       solver="gradient_descent",
       learning_rate=0.01,
       epochs=5000,
   )

   print(model.loss_history_[-1])

The following table illustrates how the training loss
changes throughout this example.

.. list-table::
   :header-rows: 1

   * - Epoch
     - Mean Squared Error
   * - 1
     - 33.2296
   * - 10
     - 0.286503
   * - 100
     - 0.015866
   * - 1000
     - :math:`3.57 \times 10^{-5}`
   * - 5000
     - :math:`6.12 \times 10^{-17}`

The learned coefficients and intercept approach those obtained
through ordinary least squares.

A low training loss alone does not guarantee accurate predictions
on unseen data.

Numerical Stability
-------------------

An excessively large learning rate or poorly scaled features
can cause parameter updates to grow uncontrollably.

Mylo raises a ``FloatingPointError`` if predictions or loss
values become non-finite.

If this occurs, consider reducing the learning rate or
scaling the input features.

A failed training attempt preserves the previously trained
model's parameters.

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
   :members: train, predict, summary, show_shapes, explain