# Mylo

[![Mylo CI](https://github.com/ethanwarriner/Mylo/actions/workflows/ci.yml/badge.svg)](https://github.com/ethanwarriner/Mylo/actions/workflows/ci.yml)

### Machine learning, step by step.

Mylo is a Python machine learning library built for understanding.
Train a model, make a prediction and follow the arithmetic behind it.

Mylo is designed for computer science students and curious programmers
who want to see how the mathematics translates into Python.

## Installation

Mylo requires Python 3.11 or later.

Install Mylo using pip.

```bash
python -m pip install mylo-ml
```

For optional pandas support, install Mylo with the pandas extra.

```bash
python -m pip install "mylo-ml[pandas]"
```

Mylo is distributed on PyPI as `mylo-ml` and imported in Python as `mylo`.

```python
from mylo.regression import LinearRegression
```

## Your first prediction

How long will it take to print seven pages? Let's train a linear regression
model on six fictional print jobs. Each page count is paired with the
printing time at the same position in the second list.

```python
from mylo.regression import LinearRegression

pages = [1, 2, 4, 6, 8, 9]
seconds = [6, 6, 11, 15, 18, 22]

model = LinearRegression()
model.train(pages, seconds)

prediction = model.predict([7])
print(f"{prediction[0]:.1f} seconds")
```

```text
17.0 seconds
```

How did Mylo get 17? Ask the trained model to show its work.

```python
model.explain([7])
```

The model learned a rate of **2 seconds per page** and an intercept of
**3 seconds per job**. Seven pages contribute 14 seconds. Adding the
intercept gives 17 seconds.

### Try a different solver

By default, Mylo uses ordinary least squares. Train a second model with
gradient descent to see how the mean squared error (MSE) changes with
each update.

```python
iterative = LinearRegression()
iterative.train(pages, seconds, solver="gradient_descent", epochs=3000)

print(f"First training MSE = {iterative.loss_history_[0]:.4f}")
print(f"Final training MSE = {iterative.loss_history_[-1]:.4f}")
```

Try changing `epochs` to `10`. How close does `iterative.predict([7])`
come to the least-squares prediction?

## Your first classification

Can we predict whether a printing job will take less than 15 seconds?

Using the same printing data from earlier, we'll label jobs that
take less than 15 seconds as `short` and the remaining jobs as `long`.

```python
from mylo.classification import KNearestNeighbors

pages = [1, 2, 4, 6, 8, 9]
labels = ["short", "short", "short", "long", "long", "long"]

model = KNearestNeighbors()
model.train(pages, labels, k=3)

predictions = model.predict([3, 7])
print(predictions.tolist())
```

```text
['short', 'long']
```

How did Mylo classify a three-page printing job?

```python
model.explain([3])
```

The three nearest examples contain two, four and one page.
All three are labelled `short`, so the model predicts `short`.

Try changing `k` or the training data and observe how the
prediction changes.

## What's available in v0.2.0

Mylo is in alpha. Follow the [project milestones](https://github.com/ethanwarriner/Mylo/milestones)
to see what's planned.

| Feature | What you can do |
| --- | --- |
| Linear regression | Predict numerical values using least squares or gradient descent. |
| Logistic regression | Estimate class probabilities and classify samples using a configurable decision threshold. |
| K-nearest neighbours | Classify samples using nearby examples, different distance metrics and voting strategies. |
| Feature standardization | Standardize features using `StandardScaler` and reverse transformations with `inverse_transform()`. |
| Model inspection | Explore learned parameters with `summary()`, inspect dimensions with `show_shapes()` and follow individual predictions with `explain()`. |
| Training history | Track mean squared error or binary cross-entropy after each gradient descent update using `loss_history_`. |
| Regression metrics | Calculate MAE, MSE, RMSE and R². |
| Classification metrics | Calculate accuracy, precision, recall and F1 score, or construct a confusion matrix. |
| Data splitting | Create reproducible training and test sets with `train_test_split()`. |
| Input validation | Use Python lists, NumPy arrays or pandas objects and inspect how Mylo reshapes your inputs. |


## Philosophy

- **Use** — Train models through a simple, consistent Python interface.
- **Understand** — Connect mathematical notation to the code that implements it.
- **Experiment** — Change the data or training settings and see how predictions change.

## Development

Clone the repository and create a virtual environment.

```bash
git clone https://github.com/ethanwarriner/Mylo.git
cd Mylo
python -m venv .venv
```

On macOS or Linux, use `python3` if needed and activate with `source .venv/bin/activate`.
In Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`.

Install Mylo in editable mode with testing, documentation and pandas support.

```bash
python -m pip install -e ".[dev,docs,pandas]"
```

Run the quality checks, build the documentation and package the library.

```bash
ruff check .
ruff format --check .
python -m pytest
python -m pytest --doctest-modules src/mylo
python -m sphinx -W -b html docs/source docs/build/html
python -m build
```

Open `docs/build/html/index.html` to read the documentation.
The wheel and source distribution are in `dist/`.

## License

Mylo is distributed under the [MIT License](https://github.com/ethanwarriner/Mylo/blob/main/LICENSE).