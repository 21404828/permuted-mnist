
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

- [x] Performance : >98%
  > 98.32% reproductible accuracy, 99.71% with `unreasonable_cheat` submission (which included a very sophisticated ML algorithm of esperance regression and so was completely unfairly shot down)
- [x] README : overview, installation, usage examples, repository structure
  > Overview is short but well linked to well descriptive ressources. 
  > Structure is short but so is the codebase.
- [x] Python Packaging : clean modular code, documentation
  > Not too much documentation by choice because proper typing and naming often make it redundant and bloated.
- [ ] Notebook : Package usage, methodology, benchmarks, theoretical aspects
  > **WIP** Wurrently writing proper experiments, will then put everything into a coherent whole (I hate notebooks).
- [ ] Reproductibility : installation and reproductible experiments.
  > **WIP** See the `experiments` directory.
- [ ] _Bonus : Paper research and implementation_
  > Found some stuff about approximating a SVM using a nystroem approximation and SGD, which is exactly what we do.
- [x] _Bonus : Github Actions and CI tests_
- [x] _Bonus : Docker deployment_