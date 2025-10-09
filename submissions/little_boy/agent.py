from __future__ import annotations
from typing import (
    List,
    Tuple,
    Dict,
    Any,
    overload,
    Optional,
    Tuple
)

import logging

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.kernel_approximation import Nystroem, RBFSampler, PolynomialCountSketch
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis, RadiusNeighborsClassifier
from sklearn.svm import SVC
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

import numpy as np

logger = logging.getLogger(__file__)

class WaterfallEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, waterfall: List[Tuple[Pipeline, float | bool, float]]) -> None:
        self.waterfall = waterfall

    def fit(self, X, y):

        for i, (clf, confidence_threshold, _) in enumerate(self.waterfall):
            logger.debug(f"Fitting estimator {i} on {str(X.shape[0])} samples")

            clf.fit(X, y)

            confidence = np.max(clf.predict_proba(X), axis=1)
            pred = clf.predict(X)
            
            if confidence_threshold is True:
                low_confidence_mask = np.ones(X.shape[0]).astype(bool)
            elif confidence_threshold is False:
                low_confidence_mask = (pred != y)
            else:    
                low_confidence_mask = (pred != y) | (confidence < confidence_threshold)

            X = X[low_confidence_mask]
            y = y[low_confidence_mask]

        return self
    
    def predict(self, X):

        y = np.zeros(X.shape[0])
        confidence = np.zeros(X.shape[0])
        low_confidence_mask = np.ones(X.shape[0]).astype(bool)

        for i, (clf, _, confidence_threshold) in enumerate(self.waterfall):
            logger.debug(f"Predicting with estimator {i} on {str(low_confidence_mask.astype(int).sum())} samples")

            current_confidence = np.zeros(X.shape[0])
            current_confidence[low_confidence_mask] = np.max(clf.predict_proba(X[low_confidence_mask]), axis=1)

            y[low_confidence_mask] = np.where(
                current_confidence[low_confidence_mask] >= confidence[low_confidence_mask],
                clf.predict(X[low_confidence_mask]),
                y[low_confidence_mask]
            )

            low_confidence_mask = low_confidence_mask & (current_confidence < confidence_threshold)

            if not np.any(low_confidence_mask):
                break

        return y


model = WaterfallEnsemble([
    (
        Pipeline([
            ("pca", PCA(n_components=75, random_state=42)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=2500,
                n_jobs=-1,
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=-1,
            ))
        ]),
        0.85,
        0.55
    ),
    (
        Pipeline([
            ("pca", PCA(n_components=50)),
            ("feature_map", Nystroem(
                kernel="polynomial",
                gamma=0.02,
                degree=3,
                n_components=2500,
                n_jobs=-1,
            )),
            ("svm", SGDClassifier(
                loss="modified_huber",
                n_jobs=-1,
            ))
        ]),
        True,
        0.55
    ),
    # (
    #     Pipeline([
    #         ("pca", PCA(n_components=75)),
    #         ("svm", SVC(
    #             kernel="poly",
    #             probability=True,
    #             cache_size=3000,
    #         ))
    #     ]),
    #     True,
    #     0.55
    # ),
    (
        Pipeline([
            ("knn", KNeighborsClassifier(
                metric="cosine",
                n_neighbors=5,
                n_jobs=-1
            )),
        ]),
        True,
        0.55
    ),
    # (
    #     Pipeline([
    #         ("knn", KNeighborsClassifier(
    #             metric="cosine",
    #             n_neighbors=5,
    #             n_jobs=-1
    #         )),
    #     ]),
    #     True,
    #     0.55
    # ),
])

class Agent():
    kwargs: Dict[str, Any]
    model: Pipeline

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def reset(self):
        self.model = clone(model)
        self.model.set_params(**self.kwargs)

    @overload
    def _preprocess(self, X: np.ndarray) -> np.ndarray:
        ...

    @overload
    def _preprocess(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ...

    def _preprocess(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)

        if X.max() > 1:
            X = X.astype(np.float32) / 255.0

        if y is not None:
            y = y.ravel()

        if y is None:
            return X
        else:
            return X, y

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        X_train, y_train = self._preprocess(X_train, y_train)

        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test = self._preprocess(X_test)

        return self.model.predict(X_test)
