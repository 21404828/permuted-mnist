
# Permuted MNIST


## Overview

This project is a participation to the ML Arena challenge [1 Minute Permuted MNIST](https://ml-arena.com/viewcompetition/8).

For an overview of the challenge and its rules see the link above.

An example of exploration an baseline agent can be found in the [demo repository](https://github.com/ml-arena/permuted_mnist/tree/main). 

## Quickstart

#### Installation

We use python3.12+ and the package and project manager [uv](https://docs.astral.sh/uv/getting-started/installation/).

Install the dependencies

```bash
uv sync
```

Then run the current evaluation with

```bash
uv run permuted_mnist
```

#### Project Structure

- `permuted_mnist/agent/` : Agent code.
- `permuted_mnist/{env,data}/` : The data and environment provided by ML-Arena.
- `permuted_mnist/evaluation/` : Evaluation logic **WIP**.


## Research & Current Benchmark

```
================================================================================
PERFORMANCE COMPARISON
================================================================================
Agent                Mean Acc     Std Acc      Min Acc      Max Acc      Total Time  
--------------------------------------------------------------------------------
nystroem-svm         98.32%       0.00%        98.32%       98.32%       30.78s
rbf-svm              96.75%       0.00%        96.75%       96.75%       17.87s
svm                  98.35%       0.00%        98.35%       98.35%       60.58s
```

I don't think non-nn models will get us much further than that (in less than 60s).