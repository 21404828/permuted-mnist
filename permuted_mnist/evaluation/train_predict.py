from typing import (
    NamedTuple
)

import logging

import numpy as np
import time

import psutil

from ..env import (
    Task
)
from ..agent import Agent
from .metric import metric

logger = logging.getLogger(__file__)

class TrainPredictResult(NamedTuple):
    y_test: np.ndarray

    accuracy: float

    train_time: float
    predict_time: float

    max_memory_usage: float

class TrainPredictConfidenceResult(NamedTuple):
    predictions: np.ndarray
    confidences: np.ndarray

    accuracy: float

    train_time: float
    predict_time: float
    predict_confidence_time: float

    max_memory_usage: float


def train_predict(
    agent: Agent,
    task: Task,
    agent_name: str = "unnamed"
) -> TrainPredictResult:
    agent.reset()

    memory_usage = psutil.Process().memory_info().rss / 1_000_000

    start_time = time.time()
    agent.train(task.X_train, task.y_train)
    train_time = time.time() - start_time
    logger.debug(f"'{agent_name}' training time: {train_time:.2f}s {memory_usage=:.2f}MB")

    memory_usage = max(memory_usage, psutil.Process().memory_info().rss / 1_000_000)

    start_time = time.time()
    predictions = agent.predict(task.X_test)
    predict_time = time.time() - start_time
    logger.debug(f"'{agent_name}' predict time: {predict_time:.2f}s {memory_usage=:.2f}MB")

    memory_usage = max(memory_usage, psutil.Process().memory_info().rss / 1_000_000)

    accuracy = metric(predictions, task.y_test)
    logger.debug(f"'{agent_name}' accuracy: {accuracy:.2f} {memory_usage=:.2f}MB")

    return TrainPredictResult(
        y_test=predictions,
        accuracy=accuracy,
        train_time=train_time,
        predict_time=predict_time,
        max_memory_usage=memory_usage
    )

def train_predict_confidence(
    agent: Agent,
    task: Task,
    agent_name: str = "unnamed"
) -> TrainPredictConfidenceResult:
    agent.reset()

    memory_usage = psutil.Process().memory_info().rss / 1_000_000

    start_time = time.time()
    agent.train(task.X_train, task.y_train)
    train_time = time.time() - start_time
    logger.debug(f"'{agent_name}' training time: {train_time:.2f}s {memory_usage=:.2f}MB")

    memory_usage = max(memory_usage, psutil.Process().memory_info().rss / 1_000_000)

    start_time = time.time()
    predictions = agent.predict(task.X_test)
    predict_time = time.time() - start_time
    logger.debug(f"'{agent_name}' predict time: {predict_time:.2f}s {memory_usage=:.2f}MB")

    memory_usage = max(memory_usage, psutil.Process().memory_info().rss / 1_000_000)

    start_time = time.time()
    confidences = np.max(agent.predict_proba(task.X_test), axis=1)
    predict_confidence_time = time.time() - start_time
    logger.debug(f"'{agent_name}' predict confidence time: {predict_confidence_time:.2f}s {memory_usage=:.2f}MB")

    memory_usage = max(memory_usage, psutil.Process().memory_info().rss / 1_000_000)

    accuracy = metric(predictions, task.y_test)
    logger.debug(f"'{agent_name}' accuracy: {accuracy:.2f} {memory_usage=:.2f}MB")

    return TrainPredictConfidenceResult(
        predictions=predictions,
        confidences=confidences,
        accuracy=accuracy,
        train_time=train_time,
        predict_time=predict_time,
        predict_confidence_time=predict_confidence_time,
        max_memory_usage=memory_usage
    )