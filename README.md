# Mylo

[![Mylo CI](https://github.com/ethanwarriner/Mylo/actions/workflows/ci.yml/badge.svg)](https://github.com/ethanwarriner/Mylo/actions/workflows/ci.yml)

### Machine learning, step by step.

Mylo is a Python machine learning library built for understanding.

Designed for computer science students and curious programmers,
Mylo aims to make machine learning accessible through readable
implementations, mathematical transparency and experimentation.

Whether you want to train a model, understand the mathematics
behind it or simply experiment with something new, Mylo gives
you the freedom to explore at your own pace.

## Philosophy

Mylo is built around three principles.

- **Use** — Build and train machine learning models through
  a simple, consistent Python interface.
- **Understand** — Explore the mathematics, algorithms and
  data structures behind each model.
- **Experiment** — Develop intuition through examples,
  visualizations and interactive exploration.

## Development Status

Mylo is currently in early development.

The project is establishing its core architecture, development
environment and documentation standards.

You can follow development through the
[project milestones](https://github.com/ethanwarriner/Mylo/milestones).

## Development

Mylo requires Python 3.11 or higher.

### Clone the repository

```bash
git clone https://github.com/ethanwarriner/Mylo.git
cd Mylo
```

### Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install development dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,docs]"
```

### Run quality checks

```bash
ruff check .
ruff format --check .
python -m pytest
```

### Build documentation

```bash
sphinx-build -b html docs/source docs/build/html
```

Open `docs/build/html/index.html` in your browser.

### Build the package

```bash
python -m build
```

Distribution files will be generated in the `dist/` directory.

## License

Mylo is distributed under the [MIT License](LICENSE).