from typing import (
    Optional
)

import numpy as np
import matplotlib.pyplot as plt

from .metric import metric
from ..agent import Agent
from ..env import Env

def learning_curve(
    agent: Agent,
    n_samples_space: np.ndarray,
    n_tasks: int = 1,
    seed: Optional[int] = None
):
    scores = []

    for n_samples in n_samples_space:
        env = Env(
            n_tasks,
            seed=seed,
            n_samples=n_samples
        )

        scores.append([])

        for task in env:
            agent.reset()
            agent.train(task.X_train, task.y_train)

            scores[-1].append(metric(
                agent.predict(task.X_test),
                task.y_test
            ))

    plt.figure()
    plt.plot(
        n_samples_space,
        np.mean(scores, axis=1)
    )
    plt.fill_between(
        n_samples_space,
        np.mean(scores, axis=1) - np.std(scores, axis=1),
        np.mean(scores, axis=1) + np.std(scores, axis=1),
        alpha=0.2
    )
    plt.xlabel("Training samples count")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.show()
