from __future__ import annotations
from typing import (
    Dict,
    Any,
    overload,
    Optional,
    Tuple
)

from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

import numpy as np

class ConfidenceEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, clf1: Pipeline, clf2: Pipeline, train_threshold: float = 0.88, predict_threshold: float = 0.55) -> None:
        self.clf1 = clf1
        self.clf2 = clf2
        self.train_threshold = train_threshold
        self.predict_threshold = predict_threshold

    def fit(self, X, y):
        self.clf1.fit(X, y)

        proba1 = np.max(self.clf1.predict_proba(X), axis=1)
        low_confidence_mask = proba1 < self.train_threshold

        self.clf2.fit(X[low_confidence_mask], y[low_confidence_mask])
        return self
    
    def predict(self, X):
        proba1 = np.max(self.clf1.predict_proba(X), axis=1)
        pred1 = self.clf1.predict(X)

        low_confidence_mask = proba1 < self.predict_threshold

        if np.any(low_confidence_mask):
            pred2 = self.clf2.predict(X[low_confidence_mask])
            proba2 = np.max(self.clf2.predict_proba(X[low_confidence_mask]), axis=1)

            pred = pred1
            pred[low_confidence_mask] = np.where(
                proba2 >= proba1[low_confidence_mask], 
                pred2, 
                pred1[low_confidence_mask]
            )

            return pred
        else:
            return pred1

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
