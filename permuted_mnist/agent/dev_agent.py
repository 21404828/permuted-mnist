from sklearn.kernel_approximation import Nystroem, RBFSampler, PolynomialCountSketch
from sklearn.linear_model import SGDClassifier, LogisticRegression
# from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis, RadiusNeighborsClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.tree import ExtraTreeClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier

from .protocol import make_sklearn_agent
from .common import (
    Downsampler,
    Subsampler,
    RotationAugmenter,
    TranslationAugmenter,
    ConfidenceEnsemble,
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



model = WaterfallEnsemble([
    (
        Pipeline([
            ("pca", PCA(n_components=75)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=2500,
                n_jobs=2,
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=2,
            ))
        ]),
        0.88,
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
        0.8,
        0.8
    ),
    (
        Pipeline([
            ("pca", PCA(n_components=75)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=500,
                n_jobs=2,
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=2,
            ))
        ]),
        0.8,
        0.8
    ),
    (
        Pipeline([
            ("knn", KNeighborsClassifier(
                metric="cosine",
                n_neighbors=5,
                n_jobs=2
            )),
        ]),
        0.8,
        0.8
    ),
    (
        Pipeline([
            ("pca", PCA(n_components=75)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=500,
                n_jobs=2,
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=2,
            ))
        ]),
        0.8,
        0.8
    ),
    (
        Pipeline([
            ("knn", KNeighborsClassifier(
                metric="cosine",
                n_neighbors=5,
                n_jobs=2
            )),
        ]),
        0.8,
        0.8
    ),
    (
        Pipeline([
            ("pca", PCA(n_components=75)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=500,
                n_jobs=2,
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=2,
            ))
        ]),
        0.8,
        0.8
    ),
])

DevAgent = make_sklearn_agent(model)
