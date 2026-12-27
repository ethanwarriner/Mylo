Mylo documentation
==================

*Machine learning, step by step.*

Mylo is a Python machine learning library built for understanding.

Designed for computer science students and curious programmers,
Mylo aims to make machine learning accessible through readable
implementations, mathematical transparency, and experimentation.

Philosophy
----------

**Use**

Build and train machine learning models through a simple,
consistent Python interface.

**Understand**

Explore the mathematics, algorithms, and data structures
behind each model.

**Experiment**

Develop intuition through examples, visualizations, and
independent exploration.

Mathematical Foundations
------------------------

Mylo aims to connect mathematical notation with its
corresponding Python implementation.

For example, mean squared error measures the average
squared difference between actual and predicted values.

.. math::

   \mathrm{MSE} = \frac{1}{n}
   \sum_{i=1}^{n}(y_i - \hat{y}_i)^2

where:

- :math:`n` is the number of samples.
- :math:`y_i` is the actual target value.
- :math:`\hat{y}_i` is the predicted target value.

Development Status
------------------

Mylo is currently in early development.

Follow the project's progress on
`GitHub <https://github.com/ethanwarriner/Mylo>`__.

API Conventions
---------------

.. toctree::
   :maxdepth: 2

   conventions/model_conventions
   conventions/input_validation

Regression
----------

.. toctree::
   :maxdepth: 2

   regression/linear_regression

Classification
--------------

.. toctree::
   :maxdepth: 2

   classification/knn
   classification/logistic_regression

Metrics
-------

.. toctree::
   :maxdepth: 2

   metrics/regression_metrics
   metrics/classification_metrics

Model Selection
---------------

.. toctree::
   :maxdepth: 2

   model_selection/train_test_split

Preprocessing
-------------

.. toctree::
   :maxdepth: 2

   preprocessing/standard_scaler