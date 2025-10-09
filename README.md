
# Permuted MNIST


## Overview

This project is a participation to the ML Arena challenge [1 Minute Permuted MNIST](https://ml-arena.com/viewcompetition/8).

For an overview of the challenge and its rules see the link above.

An example of exploration an baseline agent can be found in the [demo repository](https://github.com/ml-arena/permuted_mnist/tree/main). 

## Quickstart

#### Usage

Requires python3.12+, see [Contributing](#contributing) as we don't publish builds to pypi or any container registry.

Install (once built) with 

```bash
pip install /path/to/build/permuted_mnist*.whl
```

or 

```bash
uv pip install /path/to/build/permuted_mnist*.whl
```

or run the Docker image (once built)

``` bash
docker run permuted_mnist:dev evaluate --agent knn
```

Note : Don't forget to mount a `--volume` if you run predictions.

#### Usage Example

```bash
uv run permuted_mnist evaluate --agent knn
```

```
Agent                Mean Acc     Std Acc      Min Acc      Max Acc      Total Time  
--------------------------------------------------------------------------------
knn                  97.40%       0.00%        97.40%       97.40%       5.72s
```

```bash
uv run permuted_mnist evaluate --agent nystroem-svm-knn
```

```
Agent                Mean Acc     Std Acc      Min Acc      Max Acc      Total Time  
--------------------------------------------------------------------------------
nystroem-svm-knn     98.36%       0.00%        98.36%       98.36%       18.36s
```

See `--help` for more options.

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

#### Python Build

```bash
uv build
```

#### Docker Build

```bash
docker build --tag permuted_mnist:dev .
```

Note : We switched to a larger ubuntu-based image so that scipy doesn't need to recompile (and eventually still depend on missing shared libraries -- looking at you alpine)