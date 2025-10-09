from typing import (
    List,
    NamedTuple
)

from types import (
    ModuleType
)

import os
import importlib.util
import logging

import pytest

from permuted_mnist.agent import Agent
from permuted_mnist.evaluation import evaluate

class Submission(NamedTuple):
    file: str
    module: ModuleType

logger = logging.getLogger(__file__)

logging.basicConfig(level="DEBUG")

@pytest.fixture
def submissions() -> List[Submission]:
    submission_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "submissions"))
    submission_files = []
    submissions = []

    for root, dirs, files in os.walk(submission_dir):
        if "agent.py" in files:
            submission_files.append(os.path.join(root, "agent.py"))

    for submission_file in submission_files:
        submission_name = os.path.basename(os.path.dirname(submission_file)).strip("_")


        try:
            spec = importlib.util.spec_from_file_location(submission_name, submission_file)
            assert spec is not None
            assert spec.loader is not None
        except (FileNotFoundError, AssertionError):
            logger.warning(f"Found a potential submission in {submission_file} but couldn't load it. Ingoring it for the remaining of the test suite")
        else:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            submissions.append(Submission(file=submission_file, module=module))

            logger.info(f"Found submission {submission_file}")

    return submissions

def test_agent_protocol(submissions: List[Submission]):

    errors = []

    for submission in submissions:
        try:
            try:
                submission.module.Agent
            except KeyError as error:
                raise KeyError(f"Submission {submission.file} doesn't seem to export an Agent class") from error
            
            assert issubclass(submission.module.Agent, Agent), f"Submission {submission.file} Agent class doesn't implement the Agent Protocol"
        except Exception as error:
            errors.append(error)

    if errors:
        raise ExceptionGroup("Some submissions don't seem to implement the Agent protocol", errors)



def test_agent_accuracy(submissions: List[Submission]):

    errors = []

    for submission in submissions:

        try:
            report = evaluate(
                submission.module.Agent(),
                n_tasks=1,
                agent_name="test"
            )

            assert report.mean_accuracy > 0.9, f"Submission {submission.file} fails to reach the benchmark 0.90 accuracy"
        except Exception as error:
            errors.append(error)
    
    if errors:
        raise ExceptionGroup("Some submissions don't seem to reach the benchmark 0.90 accuracy", errors)
