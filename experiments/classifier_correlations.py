"""In a previous experiment, we discovered that the rbf svm approximation classifier performed remarkably above the others
but only where it had a confidence >0.85 (which represents 85-90% of samples).

An idea then, is to find another classifier, whih applies a sufficiently different logic, classify the remaining samples.

So we need to explore the correlation between the predictions of our various classifier.
"""
from typing import (
    Optional,
    List,
    Tuple,
    Dict
)

import numpy as np

from permuted_mnist.agent import SVMAgent, NystroemSVMAgent, KNNAgent, NystroemSVMKNNAgent, BoostingAgent, RBFSVMAgent
from permuted_mnist.evaluation import confidence_reliability_curve, train_predict, predictions_correlation_matrix, train_predict_confidence, metric
from permuted_mnist.env import Env, Task

from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from permuted_mnist.agent.protocol import make_sklearn_agent

model = Pipeline([
    ("feature_map", Nystroem(
        kernel="polynomial",
        gamma=0.02,
        degree=3,
        n_components=2500, # 3500 for best results, but blows up the 1 minute deadline (on the CI machine, runs just fine in ~25s on mine)
        n_jobs=2,
    )),
    ("svm", SGDClassifier(
        loss="modified_huber",
        n_jobs=2,
    ))
])

CustomNystroemSVMAgent = make_sklearn_agent(model)

def experiment():

    agents = {
        "boosting": BoostingAgent(),
        "rbf-svm": RBFSVMAgent(),
        "knn": KNNAgent(),
        "nystroem-svm": NystroemSVMAgent(),
    }

    env = Env()
    task = env.make_task()

    results = {
        agent_name: train_predict_confidence(agent, task, agent_name=agent_name)
        for agent_name, agent in agents.items()
    }

    low_confidence_mask = results["rbf-svm"].confidences <= 0.99

    confident_ratio = np.sum((~low_confidence_mask).astype(int)) / task.y_test.shape[0]
    confident_accuracy = metric(results["rbf-svm"].predictions[~low_confidence_mask], task.y_test[~low_confidence_mask])

    print(confident_ratio)
    print(confident_accuracy)

    # predictions = {
    #     agent_name: result.predictions[low_confidence_mask]
    #     for agent_name, result in results.items()
    # }

    # predictions_correlation_matrix(predictions)

    train_low_confidence_mask = np.max(agents["rbf-svm"].predict_proba(task.X_train), axis=1) <= 0.99

    low_confidence_task = Task(
        X_train=task.X_train[train_low_confidence_mask],
        y_train=task.y_train[train_low_confidence_mask],
        X_test=task.X_test[low_confidence_mask],
        y_test=task.y_test[low_confidence_mask]
    )

    low_confidence_results = {
        agent_name: train_predict_confidence(agent, low_confidence_task, agent_name=agent_name)
        for agent_name, agent in agents.items()
    }
    low_confidence_results["svm"] = train_predict(SVMAgent(), low_confidence_task)

    for (agent, result) in low_confidence_results.items():
        print(agent, result.accuracy, confident_ratio * confident_accuracy + (1 - confident_ratio) * result.accuracy)


if __name__ == "__main__":
    experiment()