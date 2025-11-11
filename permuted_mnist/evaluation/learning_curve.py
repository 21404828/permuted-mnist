from typing import (
    Optional,
    List,
    Dict,
    Tuple
)

import numpy as np
import time
import matplotlib.pyplot as plt

from .metric import metric
from .train_predict import train_predict
from ..agent import Agent
from ..env import Env

def learning_curve(
    agents: List[Tuple[str, Agent]],
    n_samples_space: np.ndarray | List[int],
    n_tasks: int = 1,
    seed: Optional[int] = None
):
    scores: Dict[str, List[List[float]]] = {
        agent_name: []
        for agent_name, _ in agents
    }
    times: Dict[str, List[List[float]]] = {
        agent_name: []
        for agent_name, _ in agents
    }

    n_samples_space = np.array(n_samples_space, dtype=int)

    for n_samples in n_samples_space:
        env = Env(
            n_tasks,
            seed=seed,
            n_samples=n_samples
        )

        for agent_name, _ in agents:
            scores[agent_name].append([])
            times[agent_name].append([])

        for task in env:
            for agent_name, agent in agents:
                result = train_predict(agent, task, agent_name=agent_name)

                scores[agent_name][-1].append(result.accuracy)
                times[agent_name][-1].append(result.train_time + result.predict_time)


    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 8))

    ax1.set_xlabel("Training Samples")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Global View")
    ax1.grid(alpha=0.3)

    ax2.set_ylim(0.95, 1.0)
    ax2.set_xlabel("Training Samples")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("High Accuracy Region")
    ax2.grid(alpha=0.3)

    ax3.set_xlabel("Training Samples")
    ax3.set_ylabel("Train-Predict Time")
    ax3.set_title("Time")
    ax3.grid(alpha=0.3)

    for agent_name, agent_scores in scores.items():
        ax1.plot(n_samples_space, np.mean(agent_scores, axis=1), "o-", label=agent_name)
        ax1.fill_between(
            n_samples_space,
            np.mean(agent_scores, axis=1) - np.std(agent_scores, axis=1),
            np.mean(agent_scores, axis=1) + np.std(agent_scores, axis=1),
            alpha=0.2
        )

        mask = np.mean(agent_scores, axis=1) >= 0.95
        ax2.plot(n_samples_space[mask], np.mean(agent_scores, axis=1)[mask], "o-", label=agent_name)
        ax2.fill_between(
            n_samples_space[mask],
            (np.mean(agent_scores, axis=1) - np.std(agent_scores, axis=1))[mask],
            (np.mean(agent_scores, axis=1) + np.std(agent_scores, axis=1))[mask],
            alpha=0.2
        )

    for agent_name, agent_times in times.items():
        ax3.plot(n_samples_space, np.mean(agent_times, axis=1), "o-", label=agent_name)
        ax3.fill_between(
            n_samples_space,
            np.mean(agent_times, axis=1) - np.std(agent_times, axis=1),
            np.mean(agent_times, axis=1) + np.std(agent_times, axis=1),
            alpha=0.2
        )

    ax1.legend()
    ax2.legend()
    ax3.legend()

    fig.tight_layout()
    plt.show()