Input Validation
================

Mylo accepts Python lists, NumPy arrays and optional pandas inputs.
Each row in ``X`` represents a sample. Each column represents a feature.

How Mylo reads your data
------------------------

Imagine three songs described by tempo and duration in seconds.

.. code-block:: python

   X = [[96, 180], [120, 205], [108, 224]]
   y = ["rock", "pop", "rock"]

Here, ``X`` has shape ``(3, 2)`` and ``y`` has shape ``(3,)``.
Every song has two features and one genre label.

Automatic reshaping
-------------------

What does ``[96, 120, 108]`` mean? The target count helps Mylo decide.

- Three targets give three samples with one feature each, shape ``(3, 1)``.
- One target gives one sample with three features, shape ``(1, 3)``.

During prediction, Mylo can use the feature count from training.
Without either count, a flat list becomes a single column.
You can always use nested lists to make the shape explicit.

Targets and alignment
---------------------

Regression targets must convert to finite numbers. Classification
labels can be numbers, booleans or nonblank strings. Use one kind
of label throughout.

A single target column becomes a flat vector. This keeps each
prediction paired with exactly one target when calculating metrics.

When both inputs have pandas indexes, their row labels and order
must match. Keep feature columns in the same order used for training.