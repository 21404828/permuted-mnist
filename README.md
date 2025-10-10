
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
permutated_mnist <command>                  # If built and installed
uv run permutated_mnist <command>           # If dev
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

- `permuted_mnist/agent/` : Agent code.
- `permuted_mnist/{env,data}/` : The data and environment provided by ML-Arena.
- `permuted_mnist/evaluation/` : Evaluation logic **WIP**.
- `submissions/<name>/agent.py` : Submitted agents.
- `test/` : Tests

#### Test Suite

Run the test suite with 

```bash
uv run pytest -vv --log-cli-level DEBUG
```