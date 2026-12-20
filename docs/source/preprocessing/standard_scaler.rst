Standard Scaler
===============

Standardization expresses each value in terms of its distance
from the training mean, measured in standard deviations.

Why Standardize Features?
-------------------------

Suppose we want to compare people using height in centimetres
and annual income in dollars. A difference of 10,000 dollars
can dominate a difference of 10 centimetres when we calculate
the distance between two samples.

Standardizing each feature lets us compare those differences
relative to the variation in each column.

Learning from Training Data
---------------------------

Consider two training samples.

.. list-table::
   :header-rows: 1

   * - Height (cm)
     - Annual income ($)
   * - 160
     - 40,000
   * - 180
     - 60,000

.. code-block:: python

   from mylo.preprocessing import StandardScaler

   X_train = [[160, 40000], [180, 60000]]

   scaler = StandardScaler()
   X_train_scaled = scaler.learn_transform(X_train)

   print(X_train_scaled)

.. code-block:: text

   [[-1. -1.]
    [ 1.  1.]]

The mean height is 170 cm and the population standard deviation
is 10 cm. The mean income is $50,000 and the population standard
deviation is $10,000.

The first sample is one standard deviation below the mean in
both columns. The second is one standard deviation above it.

Transforming New Data
---------------------

For a new sample with a height of 190 cm and an income of
$45,000, we use the statistics learned from the training data.

.. math::

   z_{\text{height}} = \frac{190 - 170}{10} = 2

.. math::

   z_{\text{income}} = \frac{45000 - 50000}{10000} = -0.5

.. code-block:: python

   X_test = [[190, 45000]]
   X_test_scaled = scaler.transform(X_test)

   print(X_test_scaled)

.. code-block:: text

   [[ 2.  -0.5]]

.. important::

   Split your data before learning feature statistics.
   Use ``learn_transform()`` on the training data and ``transform()``
   on the testing data. This keeps information from the test set
   out of training.

Restoring Original Values
-------------------------

.. code-block:: python

   print(scaler.inverse_transform(X_test_scaled))

.. code-block:: text

   [[  190. 45000.]]

API Reference
-------------

.. autoclass:: mylo.preprocessing.StandardScaler
   :members: learn, transform, learn_transform, inverse_transform