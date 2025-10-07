from typing import (
    Optional,
    Generator
)

import logging

import numpy as np
import time

from ..env import Env
from ..agent import Agent
from .report import (
    TaskReport,
    AgentReport
)

logger = logging.getLogger(__file__)


def evaluate(
    agent: Agent,
    n_tasks: int = 10,
    agent_name: str = "Agent",
    seed: Optional[int] = 42
) -> AgentReport:
    """Evaluates an agent accuracy."""

    env = Env(number_episodes=n_tasks)
    report = AgentReport(name=agent_name, task_reports=[])

    if seed is not None:
        env.set_seed(seed)

    logger.debug(f"Evaluating {agent_name}")

    agent.reset()

    while (task := env.get_next_task()) is not None:
        start_time = time.time()
        agent.train(task['X_train'], task['y_train'])
        train_time = time.time() - start_time
        logger.debug(f"Training time: {train_time:.2f}s")

        start_time = time.time()
        predictions = agent.predict(task['X_test'])
        predict_time = time.time() - start_time
        logger.debug(f"Prediction time: {predict_time:.4f}s")

        accuracy = env.evaluate(predictions, task['y_test'])
        logger.debug(f"Accuracy: {accuracy:.2%}")

        report.task_reports.append(TaskReport(
            accuracy=accuracy,
            train_time=train_time,
            predict_time=predict_time
        ))

    report.save()
    return report
