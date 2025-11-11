"""Evaluate the minimum confidence beyond which a model's performances drop.

For a given model, plot the accuracy versus confidence (i.e. `pred_proba()`) curve.
The idea is to determine below which confidence predictions of a model could benefit 
from a "second opinion" (i.e. a dedicated fallback model trained specifically for such cases). 
"""
from typing import (
    Optional,
    List,
    Tuple,
    Dict
)

import numpy as np
import matplotlib.pyplot as plt

from permuted_mnist.agent import Agent
from permuted_mnist.env import Env
from permuted_mnist.evaluation import metric

def confidence_reliability_curve(
    agents: List[Tuple[str, Agent]],
    n_tasks: int = 5,
    n_samples: Optional[int] = None,
    seed: Optional[int] = None
):
    accuracies_queue: Dict[str, List[np.ndarray]] = {
        agent_name: []
        for agent_name, _ in agents
    }
    alt_accuracies_queue: Dict[str, List[np.ndarray]] = {
        agent_name: []
        for agent_name, _ in agents
    }
    samples_count_queue: Dict[str, List[np.ndarray]] = {
        agent_name: []
        for agent_name, _ in agents
    }

    confidences = np.linspace(0, 1, 500, dtype=float)


    env = Env(
        n_tasks,
        seed=seed,
        n_samples=n_samples
    )

    for task in env:
        for agent_name, agent in agents:
            accuracies_queue[agent_name].append(np.zeros(500))
            alt_accuracies_queue[agent_name].append(np.zeros(500))
            samples_count_queue[agent_name].append(np.zeros(500))
            agent.reset()

            agent.train(task.X_train, task.y_train)
            y_test = agent.predict(task.X_test)

            try:
                y_test_confidence = np.max(agent.predict_proba(task.X_test), axis=1)
            except KeyError as error:
                raise ValueError("Model doesn't support probability estimates") from error

            for i, confidence in enumerate(confidences):
                confidence_mask = y_test_confidence >= confidence
                accuracy = metric(y_test[confidence_mask], task.y_test[confidence_mask])
                alt_accuracy = metric(y_test[~confidence_mask], task.y_test[~confidence_mask])
                accuracies_queue[agent_name][-1][i] = accuracy
                alt_accuracies_queue[agent_name][-1][i] = alt_accuracy
                samples_count_queue[agent_name][-1][i] = np.sum(confidence_mask.astype(int))

    accuracies = {
        agent_name: np.array(accuracies_queue[agent_name])
        for agent_name, _ in agents
    }
    alt_accuracies = {
        agent_name: np.array(alt_accuracies_queue[agent_name])
        for agent_name, _ in agents
    }
    samples_count = {
        agent_name: np.array(samples_count_queue[agent_name])
        for agent_name, _ in agents
    }
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 16))

    ax1.set_xlabel("Confidence")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Confidence Reliability")
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("High Confidence Region")
    ax2.grid(alpha=0.3)

    ax3.set_xlabel("Confidence")
    ax3.set_ylabel("Number of samples concerned")
    ax3.grid(alpha=0.3)

    ax4.set_xlabel("Confidence")
    ax4.set_ylabel("Number of samples concerned")
    ax4.grid(alpha=0.3)

    for i, agent_name in enumerate(accuracies.keys()):
        agent_accuracies = accuracies[agent_name]
        agent_alt_accuracies = alt_accuracies[agent_name]
        agent_sample_count = samples_count[agent_name]

        mean_accuracies = np.mean(agent_accuracies, axis=0)
        std_accuracies = np.std(agent_accuracies, axis=0)

        mean_alt_accuracies = np.mean(agent_alt_accuracies, axis=0)
        std_alt_accuracies = np.std(agent_alt_accuracies, axis=0)

        mean_sample_count = np.mean(agent_sample_count, axis=0)
        std_sample_count = np.std(agent_sample_count, axis=0)

        line1, = ax1.plot(confidences, mean_accuracies, label=agent_name)
        ax1.fill_between(
            confidences,
            mean_accuracies - std_accuracies,
            mean_accuracies + std_accuracies,
            alpha=0.2,
        )

        # ax1.plot(confidences, mean_alt_accuracies, label=agent_name, color=line1.get_color(), ls="--")
        # ax1.fill_between(
        #     confidences,
        #     mean_alt_accuracies - std_alt_accuracies,
        #     mean_alt_accuracies + std_alt_accuracies,
        #     alpha=0.2,
        # )
        
        ax3.plot(confidences, mean_sample_count, label=agent_name)
        ax3.fill_between(
            confidences,
            mean_sample_count - std_sample_count,
            mean_sample_count + std_sample_count,
            alpha=0.2,
        )
        
        mask = confidences >= 0.8
        ax2.plot(confidences[mask], mean_accuracies[mask], label=agent_name)
        ax2.fill_between(
            confidences[mask],
            (mean_accuracies - std_accuracies)[mask],
            (mean_accuracies + std_accuracies)[mask],
            alpha=0.2,
        )

        ax4.plot(confidences[mask], mean_sample_count[mask], label=agent_name)
        ax4.fill_between(
            confidences[mask],
            (mean_sample_count - std_sample_count)[mask],
            (mean_sample_count + std_sample_count)[mask],
            alpha=0.2,
        )

    ax1.legend()
    ax2.legend()
    ax3.legend()
    ax4.legend()

    # fig.tight_layout()
    plt.show()


