# Mylo

[![Mylo CI](https://github.com/ethanwarriner/Mylo/actions/workflows/ci.yml/badge.svg)](https://github.com/ethanwarriner/Mylo/actions/workflows/ci.yml)

### Machine learning, step by step.

Mylo is a Python machine learning library built for understanding.
Train a model, make a prediction and follow the arithmetic behind it.

Mylo is designed for computer science students and curious programmers
who want to see how the mathematics translates into Python.

## Installation

Mylo requires Python 3.11 or later. To try the current development version,
run the following command in a virtual environment.

```bash
python -m pip install "https://github.com/ethanwarriner/Mylo/archive/refs/heads/main.zip"
```

For optional pandas support, use this command instead.

```bash
python -m pip install "mylo-ml[pandas] @ https://github.com/ethanwarriner/Mylo/archive/refs/heads/main.zip"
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

## What's available in v0.1.0

Mylo is in alpha. Follow the [project milestones](https://github.com/ethanwarriner/Mylo/milestones)
to see what's planned.

| Feature | What you can do |
| --- | --- |
| Linear regression | Train with one or more features using least squares or gradient descent. |
| Model inspection | View the fitted equation with `summary()`, check dimensions with `show_shapes()` and trace a prediction with `explain()`. |
| Training progress | Display progress with `show_progress=True` and inspect the mean squared error (MSE) after each epoch with `loss_history_`. |
| Model evaluation | Calculate MAE, MSE, RMSE and R². |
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