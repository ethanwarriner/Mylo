Logistic regression
===================

Logistic regression answers a question with two possible outcomes.
For example, will a seed sprout? The model estimates a probability.
A threshold turns that probability into a decision.

Train a model
-------------

In this small, invented dataset, the first column records whether a seed
received water and the second records whether it received warmth.
A 1 means yes and a 0 means no. The target tells us whether the seed sprouted.

>>> from mylo.classification import LogisticRegression
>>> X = [[1, 0], [0, 1], [1, 1]]
>>> y = ["no", "no", "yes"]
>>> model = LogisticRegression()
>>> model.train(X, y, learning_rate=0.5, epochs=400, threshold=0.7)
>>> model.classes_.tolist()
['no', 'yes']
>>> model.predict_proba([[1, 0], [1, 1]]).round(3).tolist()
[[0.923, 0.077], [0.108, 0.892]]
>>> model.predict([[1, 0], [1, 1]]).tolist()
['no', 'yes']

The columns follow the sorted labels in ``classes_``. The second seed has
an estimated probability of 0.892 for "yes". That meets the threshold of
0.7, so the model predicts "yes". The threshold only affects the final label.
It does not change the probabilities or how the model learns.

From a score to a probability
------------------------------

The model multiplies each feature by its weight and adds an intercept.
The sigmoid function turns the resulting score (the *logit*) into the
probability of the second class.

.. math::

   z = \mathbf{x}^{\mathsf T}\mathbf{w} + b,
   \qquad p = \frac{1}{1 + e^{-z}}

A score of zero gives both classes a probability of 0.5. At the default
threshold of 0.5, this tie goes to the second class.

How training works
------------------

Mylo encodes the first class as 0 and the second as 1. Binary cross-entropy
measures how much probability the model assigns to the correct answers.
A confident wrong answer incurs a large loss.

.. math::

   L = -\frac{1}{n}\sum_{i=1}^{n}
   \left[y_i \log p_i + (1-y_i)\log(1-p_i)\right]

Mylo computes this loss directly from the scores during training. This
avoids taking the logarithm of a probability that rounded to zero.

The weights and intercept start at zero. Each epoch uses all :math:`n`
samples to calculate the errors :math:`\mathbf{e}=\mathbf{p}-\mathbf{y}`.
The learning rate :math:`\eta` controls the size of the update.

.. math::

   \mathbf{w} \leftarrow \mathbf{w} - \eta\frac{X^{\mathsf T}\mathbf{e}}{n},
   \qquad b \leftarrow b - \eta\frac{\sum_i e_i}{n}

Mylo records the loss after each update. Compare the first and last entries
to see whether the model improved on the training examples.

>>> len(model.loss_history_)
400
>>> model.loss_history_[-1] < model.loss_history_[0]
True

If the loss grows or training overflows, try a smaller learning rate or
scale the features. Each call to ``train()`` starts from scratch. If it
fails, the previous successful model remains available.

Inspect a trained model
-----------------------

Use a small example to see how the threshold changes the decision.
The model below learns one weight in a single update.

>>> from mylo.classification import LogisticRegression
>>> demo = LogisticRegression()
>>> demo.train([-1, 1], ["no", "yes"], learning_rate=1, epochs=1, threshold=0.7)
>>> demo.summary()  # doctest: +ELLIPSIS
Logistic Regression - Summary
...
>>> demo.show_shapes([1, 2, 3], show_math=True)  # doctest: +ELLIPSIS
Logistic Regression - Shapes
...
    Probabilities   (3, 2) (one column per class)
    Predictions     (3,) (one label per sample)

Each row has two probabilities, one for each label, and one prediction.
The arrow in the feature and target rows shows how Mylo reshaped the input.
Omit the samples to see the dimensions for a batch the size of the training set.

>>> demo.explain([1, 2, 3], sample_index=0)  # doctest: +ELLIPSIS
Logistic Regression - Step-by-Step Prediction
...
    P(yes) = 0.622459 < 0.7
    Choose yes at or above the threshold, otherwise no.
    Final prediction    no
>>> demo.predict([1, 2, 3]).tolist()
['no', 'yes', 'yes']

For the first sample, "yes" is more likely than "no", but its probability
falls below 0.7. With the default threshold of 0.5, the same probability
would give "yes". The comparison uses the full probability before rounding.

All three methods print their results and return ``None``. Call ``train()``
first. Use a boolean for ``show_math`` and a zero-based row position for
``sample_index``. For a DataFrame, keep the training column order.

API reference
-------------

.. autoclass:: mylo.classification.LogisticRegression
   :members: