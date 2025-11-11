
import numpy as np

from permuted_mnist.agent import SVMAgent, NystroemSVMAgent, KNNAgent, NystroemSVMKNNAgent, BoostingAgent, RBFSVMAgent
from permuted_mnist.evaluation import confidence_reliability_curve

def experiment():

    confidence_reliability_curve(
        [
            ("boosting", BoostingAgent()),
            ("rbf-svm", RBFSVMAgent()),
            ("knn", KNNAgent()),
            ("nystroem-svm", NystroemSVMAgent()),
        ],
        n_tasks=5,
        # n_samples=5000
    )

if __name__ == "__main__":
    experiment()