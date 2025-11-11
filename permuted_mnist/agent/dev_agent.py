from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from .protocol import make_sklearn_agent
from .common import (
    WaterfallEnsemble
)

model = WaterfallEnsemble([
    (
        Pipeline([
            ("pca", PCA(n_components=75, random_state=42)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=2500,
                n_jobs=2,
                # random_state=42
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=2,
                # random_state=42
            ))
        ]),
        0.85,
        0.55
    ),
    (
        Pipeline([
            ("pca", PCA(n_components=75)),
            ("svm", SVC(
                kernel="poly",
                probability=True,
                cache_size=3000,
            ))
        ]),
        True,
        0.55
    ),
    (
        Pipeline([
            ("knn", KNeighborsClassifier(
                metric="cosine",
                n_neighbors=5,
                n_jobs=2
            )),
        ]),
        True,
        0.55
    ),
])


DevAgent = make_sklearn_agent(model)
