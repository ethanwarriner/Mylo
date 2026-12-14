Model Selection
===============

Model selection utilities help evaluate how well a machine learning
model generalizes to previously unseen data.

Train-Test Split
----------------

A common approach to evaluating a model is to divide a dataset
into two independent subsets.

- **Training set** - Used to train the model.
- **Testing set** - Used to evaluate the trained model.

Evaluating a model on unseen data provides an indication of how 
well it may perform on future observations.

Stratified Sampling
-------------------

Stratified sampling aims to preserve the proportion of each
class across both subsets.

Consider a dataset containing 100 samples.

.. list-table::
    :header-rows: 1

    * - Class
      - Original
      - Training (80%)
      - testing (20%)
    * - Cat 
      - 60
      - 48
      - 12
    * - Dog
      - 30
      - 24
      - 6
    * - Bird
      - 10
      - 8
      - 2

Each subset retains the original class distribution.

For smaller datasets, exact proportions may be impossible because
samples must be allocated as whole numbers.

API Reference
-------------

.. autofunction:: mylo.model_selection.train_test_split