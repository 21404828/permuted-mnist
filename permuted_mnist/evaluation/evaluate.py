from typing import (
    Optional,
)

import logging

from ..env import (
    Env,
)
from ..agent import Agent
from .report import (
    TaskReport,
    AgentReport
)
from .train_predict import train_predict

logger = logging.getLogger(__file__)


def evaluate(
    agent: Agent,
    n_tasks: int = 10,
    n_samples: Optional[int] = None,
    agent_name: str = "unnamed agent",
    seed: Optional[int] = 42
) -> AgentReport:
    """Evaluates an agent accuracy."""

    env = Env(n_tasks, n_samples=n_samples, seed=seed)
    report = AgentReport(name=agent_name, task_reports=[])

    logger.debug(f"Evaluating {agent_name}")


    for task in env:
        result = train_predict(agent, task=task, agent_name=agent_name)

        report.task_reports.append(TaskReport(
            accuracy=result.accuracy,
            train_time=result.train_time,
            predict_time=result.predict_time,
            max_memory_usage=result.max_memory_usage
        ))

    report.save()
    return report
