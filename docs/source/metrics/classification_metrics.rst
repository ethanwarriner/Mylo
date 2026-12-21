Classification Metrics
======================

Two email filters both achieve 70% accuracy. One catches two
spam messages. The other lets every spam message through.
How can they have the same accuracy?

Comparing Two Filters
---------------------

Seven of the ten messages are legitimate and three are spam.
We use ``0`` for legitimate email and ``1`` for spam.

>>> from mylo.metrics import (
...     accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
... )
>>> actual = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
>>> filter_a = [0, 0, 0, 0, 0, 1, 1, 0, 1, 1]
>>> filter_b = [0] * 10
>>> accuracy_score(actual, filter_a)
0.7
>>> accuracy_score(actual, filter_b)
0.7

Accuracy is the fraction of predictions that are correct.
Filter B achieves 70% accuracy simply by choosing the more
common class every time. When classes are imbalanced, accuracy
alone can hide poor performance on the less common class.

Reading a Confusion Matrix
--------------------------

Rows represent actual classes and columns represent predictions.
The label order applies to both axes.

>>> confusion_matrix(actual, filter_a, labels=[0, 1])
array([[5, 2],
       [1, 2]])

Treating spam as the positive class gives four possible outcomes.

.. list-table::
   :header-rows: 1

   * - Actual class
     - Predicted legitimate
     - Predicted spam
   * - Legitimate
     - 5 true negatives (TN)
     - 2 false positives (FP)
   * - Spam
     - 1 false negative (FN)
     - 2 true positives (TP)

The diagonal contains the seven correct predictions. Filter A
sent two legitimate messages to the spam folder and let one
spam message reach the inbox.

Precision and Recall
--------------------

**Precision** asks how many messages in the spam folder actually
were spam. Read down the predicted spam column.

.. math::

   P = \frac{TP}{TP + FP} = \frac{2}{2 + 2} = 0.5

>>> precision_score(actual, filter_a, positive_label=1)
0.5

**Recall** asks how many of the actual spam messages the filter
caught. Read across the actual spam row.

.. math::

   R = \frac{TP}{TP + FN} = \frac{2}{2 + 1} \approx 0.6667

>>> round(recall_score(actual, filter_a, positive_label=1), 4)
0.6667

A stricter filter might catch more spam and raise recall.
If it also flags more legitimate messages, precision may drop.

F1 Score
--------

F1 combines precision and recall using their harmonic mean.
It is useful when both types of error matter.

.. math::

   F_1 = \frac{2TP}{2TP + FP + FN}
       = \frac{4}{4 + 2 + 1} \approx 0.5714

>>> round(f1_score(actual, filter_a, positive_label=1), 4)
0.5714
>>> f1_score(actual, filter_b, positive_label=1)
0.0

Filter B caught none of the three spam messages, so its recall
and F1 score for spam are both zero. Its precision for spam is
undefined because it never predicted spam. Mylo returns ``NaN``
and issues an ``UndefinedMetricWarning`` for that score.

Multiclass Classification
-------------------------

For each class, Mylo treats that class as positive and groups
all remaining classes together as negative.

>>> actual = ["Cat", "Dog", "Dog", "Dog", "Bird"]
>>> predicted = ["Cat", "Cat", "Cat", "Dog", "Bird"]
>>> precision_score(actual, predicted).round(4).tolist()
[1.0, 0.3333, 1.0]

The scores follow the sorted class order of Bird, Cat and Dog.
Only one of the three predictions of Cat was correct.

Use ``positive_label`` to request a single class.

>>> precision_score(actual, predicted, positive_label="Dog")
1.0
>>> round(recall_score(actual, predicted, positive_label="Dog"), 4)
0.3333

The model correctly identified the only sample it called Dog,
but it missed two of the three actual dogs.

API Reference
-------------

.. autofunction:: mylo.metrics.accuracy_score

.. autofunction:: mylo.metrics.confusion_matrix

.. autofunction:: mylo.metrics.precision_score

.. autofunction:: mylo.metrics.recall_score

.. autofunction:: mylo.metrics.f1_score