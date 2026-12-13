Model Conventions
=================

.. note::

    Mylo is currently under development. This page describes 
    the intended model interface and behaviour. Some features 
    have not yet been implemented.

Mylo provides a consistent interface across its machine
learning models. Each model follows three fundamental
stages: initialization, training, and prediction.

Initialization
--------------

Models are initialized without requiring training data
or hyperparameters.

.. code-block:: python

    model = LinearRegression()

A newly initialized model has no learned parameters
and must be trained before making predictions.

Training
--------

Supervised learning models accept features and targets.

.. code-block:: python 

    model.train(X, y)

Unsupervised learning models accept features alone.

.. code-block:: python

    model.train(X)

Training modifies the existing model in place and
returns ``None``.

Prediction
----------

Trained models generate predictions using new observations.

.. code-block:: python 

    predictions = model.predict(X_test)

Predictions are returned as a NumPy array containing
one prediction per observation.

Hyperparameters 
---------------

Hyperparameters control how a model learns from data.
Their values can be specified when calling ``train()``.

Mylo provides default values for supported hyperparameters,
allowing models to be trained with minimal configuration.

.. code-block:: python 

    model.train(X, y)

Users can customize individual hyperparameters as needed.

.. code-block:: python

    model.train(
        X,
        y,
        solver="gradient_descent",
        learning_rate=0.01,
        epochs=1000,
    )

All training hyperparameters are keyword-only arguments.
This makes their purpose explicit and allows them to be
provided in any order.

Hyperparameters are validated before training begins.
The configuration associated with the most recent
successful training operation is retained by the model.

Learned Attributes
------------------

Attributes learned, calculated, or recorded during training
are identified by a trailing underscore.

These attributes allow users to inspect the internal state
of a trained model and understand how mathematical quantities
are represented in Python.

For example, linear regression is defined as 

.. math::

    \hat{y} = X\mathbf{w} + b 

The coefficient vector :math:`\mathbf{w}` and intercept
:math:`b` can be accessed directly through the model.

.. code-block:: python

    model.coefficients_
    model.intercept_

Common learned attributes include:

.. list-table::
    :header-rows: 1

    * - Attribute
      - Description
    * - ``coefficients_``
      - Learned coefficients.
    * - ``intercept_``
      - Learned intercept.
    * - ``loss_history``
      - Recorded training losses.
    * - ``n_features_``
      - Number of input features.
    * - ``n_samples_``
      - Number of training observations.
    * - ``classes_``
      - Unique classification labels.
    * - ``centroids_``
      - Learned cluster centres.

Available attributes depend on the selected algorithm.

Before training, learned values are initialized to ``None``
and history collections are initialized as empty lists.

Users should treat learned attributes as read-only.

Retraining Behaviour
--------------------

Each call to ``train()`` trains the model from scratch.

Users can reuse an existing model instance to experiment
with different datasets, hyperparameters, and training
configurations.

.. code-block:: python

    model = LinearRegression()

    model.train(X, y, epochs=100)
    model.train(X, y, epochs=500)

The second training operation performs 500 epochs.
Training history from the previous operation is replaced.

Successful Retraining
~~~~~~~~~~~~~~~~~~~~~~

Following a successful training operation, the model
replaces its previously learned state, including:

- Learned parameters.
- Training configuration.
- Training history and recorded snapshots.
- Feature information.
- Learned preprocessing statistics, where applicable.

Unspecified hyperparameters use their default values 
for each training operation.

Failed Retraining
~~~~~~~~~~~~~~~~~

If a training operation fails, Mylo preserves the state 
of the most recent successful training operation.

Users can continue making predictions with the previously
trained model after handling the exception.

If the initial training operation fails, the model remains
untrained.

Incremental training and warm starts are currently
unsupported.

Model Inspection
----------------

Mylo provides optional inspection methods that allow users 
to explore how models learn and generate predictions.

Inspection methods are designed to support independent
learning without introducting unnecessary complexity into
the standard training and prediction workflow.

Available information depends on the selected algorithm.

Model Summary
~~~~~~~~~~~~~

The ``summary()`` method provides an overview of a trained
model, including its training configuration, learned
parameters, and relevant performance information.

Shape Inspection
~~~~~~~~~~~~~~~~

The ``show_shapes()`` method displays the dimensions of
relevant matrices, vectors, and learned parameters.

It also identifies automatic input transformations,
allowing users to understand how their original data
is represented internally.

Model Explanation
~~~~~~~~~~~~~~~~~

The ``explain()`` method provides an intuitive explanation 
of the algorithm and its mathematical operations.

Where applicable, users can inspect individual predictions,
numerical calculations, and recorded training iterations.

Training History
~~~~~~~~~~~~~~~~

The ``history()`` method provides organized access to 
available training records.

Optional pandas DataFrame conversion supports further
analysis and experimentation.

Training Snapshots 
~~~~~~~~~~~~~~~~~~

Detailed training snapshots are disabled by default.

When enabled, snapshots preserve selected intermediate
model states at a configurable recording interval.

Depending on the algorithm, recorded information may
include:

- Iteration or epoch number.
- Learned coefficients and intercepts.
- Training loss.
- Centroid positions.
- Cluster assignments.

The final training state is always included when 
snapshot recording is enabled.

Detailed recording may increase memory consumption.
Users can adjust the recording interal to reduce
storage requirements.

Standard training and prediction remain available
without enabling inspection features.

Exceptions and Warnings
-----------------------

Mylo aims to provide clear and actionable feedback when
users encounter invalid inputs, incorrect configurations,
or unexpected training behaviour.

Error messages should communicate what went wrong,
what was expected, and how the problem can be corrected.

Exceptions
~~~~~~~~~~

Mylo defines a small collection of exceptions for
common machine learning operations.

.. list-table::
    :header-rows: 1

    * - Exception 
      - Description 
    * - ``MyloError``
      - Base exception for Mylo-specific errors.
    * - ``NotTrainedError``
      - An operation requires a trained model.
    * - ``InvalidShapeError``
      - Input dimensions are invalid or ambiguous.
    * - ``FeatureMismatchError``
      - Prediction features differ from training features.
    * - ``InvalidParameterError``
      - A supplied hyperparameter is invalid.

Standard Python exceptions are used where appropriate.

Warnings
~~~~~~~~

Warnings communicate potential problems that do not 
necessarily prevent an operation from completing.

.. list-table::
    :header-rows: 1

    * - Warning 
      - Description 
    * - ``MyloWarning``
      - Base warning for Mylo-specific warnings.
    * - ``ConvergenceWarning``
      - An algorithm did not satisfy its convergence criterion.
    
Training failures preserve the state of the most recent 
successful training operation.

Default Behaviour
~~~~~~~~~~~~~~~~~

Successful operations remain silent by default.

Additional information is available through model 
inspection methods and optional verbose output.

Automatic input transformations are available for 
inspection without producing unnecessary warnings.