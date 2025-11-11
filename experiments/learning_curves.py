
import numpy as np

from permuted_mnist.agent import SVMAgent, NystroemSVMAgent, KNNAgent, NystroemSVMKNNAgent, BoostingAgent, RBFSVMAgent
from permuted_mnist.evaluation import learning_curve

def experiment():

    learning_curve(
        [
            ("svm", SVMAgent()),
            ("boosting", BoostingAgent()),
            ("rbf", RBFSVMAgent()),
            ("knn", KNNAgent()),
            ("nystroem-svm", NystroemSVMAgent()),
            ("nystroem-svm-knn", NystroemSVMKNNAgent())
        ],
        n_samples_space=[500, 1000, 2500, 5000, 7500, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 50000, 60000],
        n_tasks=5,
    )

if __name__ == "__main__":
    experiment()