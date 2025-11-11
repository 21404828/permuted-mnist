from typing import (
    Optional,
    List,
    Dict,
    Tuple
)

import numpy as np
import matplotlib.pyplot as plt

from permuted_mnist.evaluation.train_predict import train_predict
from permuted_mnist.agent import Agent
from permuted_mnist.env import Env
from permuted_mnist.agent import SVMAgent, NystroemSVMAgent, KNNAgent, BoostingAgent, RBFSVMAgent, LittleBoyAgent

def model_comparison(
    agents: List[Tuple[str, Agent]],
    n_tasks: int = 1,
    seed: Optional[int] = None
):
    accuracies: Dict[str, List[float]] = {
        agent_name: []
        for agent_name, _ in agents
    }

    env = Env(
        n_tasks,
        seed=seed,
    )

    for task in env:
        for agent_name, agent in agents:
            result = train_predict(agent, task, agent_name=agent_name)

            accuracies[agent_name].append(result.accuracy)
    
    agent_names = []
    mean_accuracies = []
    std_accuracies = []

    for agent_name, agent_accuracies in accuracies.items():
        agent_names.append(agent_name)
        mean_accuracies.append(np.mean(agent_accuracies))
        std_accuracies.append(np.std(agent_accuracies))

    fig, ax = plt.subplots(figsize=(10, 6))
        
    bars = ax.bar(
        agent_names, 
        mean_accuracies, 
        yerr=std_accuracies, 
        capsize=10, 
        color=plt.cm.viridis(np.linspace(0, 1, len(agent_names)))
    )

    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison")
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f'{height:.4f}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center", 
            va="bottom"
        )

    # plt.ylim(max(0, min_score - 0.1), max(max_score + 0.1, 1)) 
    plt.grid(axis="y", linestyle="--")
    plt.tight_layout()
    plt.show()



def experiment():

    model_comparison(
        [
            ("svm", SVMAgent()),
            ("boosting", BoostingAgent()),
            ("knn", KNNAgent()),
            ("rbf-svm", RBFSVMAgent()),
            ("nystroem-svm", NystroemSVMAgent()),
            ("little-boy", LittleBoyAgent())
        ],
        n_tasks=5,
    )

if __name__ == "__main__":
    experiment()