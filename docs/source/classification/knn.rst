K-Nearest Neighbours (KNN)
==========================

How can a point be closest to a red sample but still be classified as
blue? The answer depends on how many neighbours vote and how much each
vote counts.

In this example, four points on a map are labelled by colour. We want
to classify a new point at the origin, :math:`(0, 0)`. Both coordinates
are measured in metres.

Training a Classifier
---------------------

Each row of ``X`` contains the coordinates of one point. The label at the
same position in ``y`` gives its colour.

>>> from mylo.classification import KNearestNeighbors
>>> X = [[3, 4], [1, 0], [0, 6], [9, 0]]
>>> y = ["Blue", "Red", "Blue", "Green"]
>>> query = [[0, 0]]
>>> model = KNearestNeighbors()
>>> model.train(X, y, k=3)
>>> model.predict(query).tolist()
['Blue']

KNN uses **instance-based learning**. Training stores independent copies
of the points and their labels. At prediction time, the model uses the
coordinates to find neighbours and their labels to decide how they vote.

Reading the Model Summary
-------------------------

Call ``summary()`` after training to check which data and settings the
model will use. You can call it before making a prediction. It takes no
arguments and prints the report only when you ask for it.

Here are the relevant parts of the report for our four points.

>>> model.summary()  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
K-Nearest Neighbors - Summary
...
Model Information
    Training samples    4
    Input features      2
    Unique classes      3
...
    Neighbors (k)       3
    Distance metric     Euclidean
    Voting strategy     Uniform
...
    Class                    Samples     Percentage
    Blue                           2         50.00%
    Green                          1         25.00%
    Red                            1         25.00%
...
    Total                          4        100.00%
...

The two input features, ``x1`` and ``x2``, are the horizontal and vertical
coordinates. When the training data supplies column names, the report
shows each name beside its feature number.

The **Class Distribution** table counts all training points. If
:math:`n_c` points belong to class :math:`c` out of :math:`n` training
points, the percentage for that class is

.. math::

   \frac{n_c}{n} \times 100\%.

Blue accounts for :math:`2/4 = 50\%` of the training set. For the query
at the origin, two of the three nearest neighbours are blue. Under
uniform voting, this gives Blue :math:`2/3` of the votes, or about
:math:`66.67\%`. The training distribution stays the same when you
change the query, but the neighbours and their votes can change.

The report lists up to 20 features and 20 classes. It shows how many
features were omitted and combines additional classes into a single
**(Remaining classes)** row. All training samples count towards the total.
The class order follows the columns of ``predict_proba()``.

Inspecting the Neighbours
-------------------------

Use ``kneighbors()`` to see which observations contributed to the prediction.

>>> distances, indices = model.kneighbors(query)
>>> distances.tolist()
[[1.0, 5.0, 6.0]]
>>> indices.tolist()
[[1, 0, 2]]
>>> model.y_train_[indices].tolist()
[['Red', 'Blue', 'Blue']]

The first neighbour is training row 1, one metre away. The next two
neighbours are both blue. With one vote per neighbour, Blue wins 2 to 1.

Each output has shape ``(n_queries, k)``. Reading the same position in
both arrays gives the distance and training index of one neighbour.

Measuring Distance
------------------

For a query :math:`q` and a training point :math:`x` with :math:`d`
features, Euclidean distance measures the straight-line distance.

.. math::

   D_E(q,x) = \sqrt{\sum_{j=1}^{d}(q_j-x_j)^2}

Manhattan distance adds the absolute differences along each axis.

.. math::

   D_M(q,x) = \sum_{j=1}^{d}|q_j-x_j|

For the blue point at :math:`(3,4)`, the Euclidean distance from the
origin is :math:`\sqrt{3^2+4^2}=5` metres. The Manhattan distance is
:math:`|3|+|4|=7` metres.

.. list-table:: Distances from the origin in metres
   :header-rows: 1

   * - Training index
     - Point
     - Label
     - Euclidean
     - Manhattan
   * - 0
     - (3, 4)
     - Blue
     - 5
     - 7
   * - 1
     - (1, 0)
     - Red
     - 1
     - 1
   * - 2
     - (0, 6)
     - Blue
     - 6
     - 6
   * - 3
     - (9, 0)
     - Green
     - 9
     - 9

Changing the metric swaps the order of the two blue neighbours.

>>> model.train(X, y, k=3, metric="manhattan")
>>> distances, indices = model.kneighbors(query)
>>> distances.tolist()
[[1.0, 6.0, 7.0]]
>>> indices.tolist()
[[1, 2, 0]]

Choosing K
----------

The parameter ``k`` controls how many observations vote. Compare the
same query using one and three neighbours with Euclidean distance.

>>> model.train(X, y, k=1, metric="euclidean")
>>> model.predict(query).tolist()
['Red']
>>> model.train(X, y, k=3, metric="euclidean")
>>> model.predict(query).tolist()
['Blue']

A small :math:`k` makes the result sensitive to individual observations.
A larger :math:`k` can reduce the influence of noise, but it can also
include distant points from other groups. Compare candidate values on
validation data and reserve the test set for final evaluation.

Comparing Voting Strategies
----------------------------

Uniform Voting
~~~~~~~~~~~~~~

With ``voting="uniform"``, each neighbour contributes one vote. The
estimated probability of a class is its vote count divided by :math:`k`.

>>> model.classes_.tolist()
['Blue', 'Green', 'Red']
>>> model.predict_proba(query).round(4).tolist()
[[0.6667, 0.0, 0.3333]]

The columns always follow ``classes_``. Green keeps its column even
though none of the three nearest neighbours is green.

Inverse-Distance Voting
~~~~~~~~~~~~~~~~~~~~~~~

With ``voting="inverse_distance"``, a nearby point can outweigh several
more distant points. For positive distances, a neighbour at distance
:math:`D_i` receives weight proportional to :math:`1/D_i`.

The nearest red point receives weight 1. The two blue points together
receive :math:`1/5 + 1/6 = 11/30`. The total weight is :math:`41/30`.

Dividing each class's weight by the total gives

.. math::

   \hat{P}(\mathrm{Blue}) = \frac{11}{41}, \qquad
   \hat{P}(\mathrm{Green}) = 0, \qquad
   \hat{P}(\mathrm{Red}) = \frac{30}{41}.

>>> model.train(X, y, k=3, metric="euclidean", voting="inverse_distance")
>>> model.predict_proba(query).round(4).tolist()
[[0.2683, 0.0, 0.7317]]
>>> model.predict(query).tolist()
['Red']

The same three points voted in both cases. Giving more weight to the
nearest point changed the prediction. These probabilities describe
local voting support and may be poorly calibrated on unseen data.

Exact Matches and Ties
----------------------

Under inverse-distance voting, if any selected neighbours have zero
distance, only those exact matches vote. Each receives equal weight.

>>> model.predict_proba([[3, 4]]).tolist()
[[1.0, 0.0, 0.0]]

Two different ties can occur.

- **Equal distances.** Mylo preserves training order. If only one
  place remains, the earlier training row gets it.
- **Equal voting scores.** Among the classes tied for the highest
  score, the first one encountered in neighbour order wins.

With two uniform votes, Red and Blue each receive half the votes.
Red wins because its neighbour is closer.

>>> model.train(X, y, k=2, voting="uniform")
>>> model.predict_proba(query).tolist()
[[0.5, 0.0, 0.5]]
>>> model.predict(query).tolist()
['Red']

Use ``predict()`` to apply this rule. Choosing the first maximum in
the probability array would favour the first tied class in column order.

Feature Scaling
---------------

Suppose the same map records horizontal distances in centimetres and
vertical distances in metres. The red point now appears 100 units away,
while the blue point at :math:`(0,6)` still appears only 6 units away.

>>> X_mixed = [[300, 4], [100, 0], [0, 6], [900, 0]]
>>> model.train(X_mixed, y, k=1)
>>> model.predict(query).tolist()
['Blue']

For physical distances, convert both coordinates to the same unit.
For features such as height and income, standardization can help keep
one feature's numerical scale from dominating the distance.

Learn the scaling statistics on the training set alone. Reuse those
statistics for every query to avoid data leakage.

>>> from mylo.preprocessing import StandardScaler
>>> scaler = StandardScaler()
>>> X_scaled = scaler.learn_transform(X_mixed)
>>> model.train(X_scaled, y, k=1)
>>> model.predict(scaler.transform(query)).tolist()
['Red']

Computational Cost
------------------

Mylo retains :math:`n` training observations with :math:`d` features,
requiring :math:`O(nd+n)` storage for features and labels. For each
query, it computes all distances in :math:`O(nd)` time and sorts them
in :math:`O(n \log n)` time. Reducing :math:`k` reduces the number
of votes but leaves the distance calculations and full sort unchanged.

API Reference
-------------

.. autoclass:: mylo.classification.KNearestNeighbors
   :members: train, predict, predict_proba, kneighbors, summary
   :undoc-members:
