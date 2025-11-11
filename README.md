
# Permuted MNIST


## Overview

This project is a participation to the ML Arena challenge [1 Minute Permuted MNIST](https://ml-arena.com/viewcompetition/8).

For an overview of the challenge and its rules see the link above.

An example of exploration an baseline agent can be found in the [demo repository](https://github.com/ml-arena/permuted_mnist/tree/main). 

## Quickstart

#### Usage

Requires python3.12+, see [Contributing](#contributing) as we don't publish builds to pypi or any container registry.

Run with 

```bash
uv run permutated_mnist <command>           # If dev
permutated_mnist <command>                  # If built and installed
docker run permutated_mnist:dev <command>   # If built (image)
```

#### Evaluating an Agent on Tasks provided by the ML Arena Challenge 

```bash
permuted_mnist evaluate --agent knn
```

```
Agent                Mean Acc     Std Acc      Min Acc      Max Acc      Total Time  
--------------------------------------------------------------------------------
knn                  97.40%       0.00%        97.40%       97.40%       5.72s
```

```bash
permuted_mnist evaluate --agent nystroem-svm-knn
```

```
Agent                Mean Acc     Std Acc      Min Acc      Max Acc      Total Time  
--------------------------------------------------------------------------------
nystroem-svm-knn     98.36%       0.00%        98.36%       98.36%       18.36s
```

Other options include :

- `-n` : The number of tasks to simulate (defaults to 1)
- `--seed` : The rng seed to use (defaults to None)

#### Generating a Sample & Running Predictions

```bash
permuted_mnist sample
```

..extracts an image from the MNIST dataset into the current working directory..

Other options include :

- `-n` : Number of samples to extract
- `--dir` : Directory to extract them into

```bash
permuted_mnist predict --agent nystroem-svm-knn
```

```
6-6284110547418876324.png : 6 predicted as 6
7-5151828496258240127.png : 7 predicted as 7
```

...predicts the label of all images found in the current working directory.

Other options include :

- `--file` : Path to image file (or directory containing image files) to predict


## Contributing

We use python3.12+ and the package and project manager [uv](https://docs.astral.sh/uv/getting-started/installation/).

Install the dependencies

```bash
uv sync
```

Then run the CLI with

```bash
uv run permuted_mnist --help
```

#### Python Build

```bash
uv build
```

#### Docker Build

```bash
docker build --tag permuted_mnist:dev .
```

Note : We switched to a larger ubuntu-based image so that scipy doesn't need to recompile (and eventually still depend on missing shared libraries -- looking at you alpine)

#### Project Structure

- `permuted_mnist/__main__.py` : Entrypoint. Command-Line Interface.
- `permuted_mnist/agent/` : Agent code.
- `permuted_mnist/agent/protocol.py` : Agent protocol.
- `permuted_mnist/agent/common/` : Some custom pre/post-processing pipelines and a custom ensemble classifier.
- `permuted_mnist/{env,data}/` : The data and environment provided by ML-Arena. Reworked to support custom operations.
- `permuted_mnist/evaluation/` : Evaluation logic : metric, learning curve, evaluation reports, etc
- `submissions/<name>/agent.py` : Submitted agents.
- `experiments/` : Reproductible experiments (using code from `permuted_mnist` but basically useless to include in the python package).
- `test/` : Tests

#### Test Suite

Run the test suite with 

```bash
uv run pytest -vv --log-cli-level DEBUG
```

#### TODO 

- [x] Code Quality & Structure

  - [x] Package installable via pip/project.toml (3pts)
  - [x] Clear functions <50 lines, no duplication (2pts)
  - [x] Clear separation: agents/evaluation/utils/... modules (2pts)
  - [x] No unused imports/functions (2pt)

      _We voluntarily kept now unused common pre/post-processing functions and ensemble methods in `permuted_mnist/agent/common/` because they may be useful for further model experiments._

  - [x] Syntax and variables are meaningful (1pt)

- [x] Evaluation Package

  - [x] Evaluation and metrics implementations (3pts)
  - [x] Performance comparison table/plot (2pts) 
  - [x] Resources: Memory/time tracking system (2pts)
  - [x] Easy Reproducibility (2pts)
  - [x] Save/load trained agents/model (1pt)

- [x] Benchmark Algorithms

  - [x] Distinct algorithms implemented (5pts)
  - [x] Documented hyperparameter choices (3pts) _(cf. notebook)_
  - [x] Failed experiments documented (2pts) _(cf. notebook)_

- [x] Resume Notebook (report.ipynb)

  _(cf. notebook)_

- [x] README & Documentation

  - [x] Installation works in one command (2pts)
  - [x] Training/evaluation example commands (1pt)
  - [x] Repository structure diagram (1pt)
  - [x] Dependencies list with versions (1pt)


- [x] CI/CD Pipeline

  - [x] GitHub Actions
  - [x] unit tests
  - [x] automated evaluation runs