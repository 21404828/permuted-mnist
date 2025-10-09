from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from .protocol import make_sklearn_agent
from .common import (
    ConfidenceEnsemble,
)

model = ConfidenceEnsemble(
    Pipeline([
        ("pca", PCA(n_components=75, random_state=42)),
        ("feature_map", Nystroem(
            kernel="polynomial",
            gamma=0.02,
            degree=3,
            n_components=2500,
            n_jobs=2,
            random_state=42
        )),
        ("svm", SGDClassifier(
            loss="modified_huber",
            n_jobs=2,
            random_state=42
        ))
    ]),
    Pipeline([
        ("knn", KNeighborsClassifier(
            metric="cosine",
            n_neighbors=5,
        )),
    ]),
    train_threshold=0.88,
    predict_threshold=0.55
)

NystroemSVMKNNAgent = make_sklearn_agent(model)
