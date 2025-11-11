from __future__ import annotations
from typing import (
    Dict,
    Any,
    overload,
    Optional,
    Tuple
)

from sklearn.base import clone
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

import numpy as np


model = Pipeline([
    ("pca", PCA(n_components=75, random_state=42)),
    ("feature_map", Nystroem(
        kernel="polynomial",
        gamma=0.02,
        degree=3,
        n_components=3500,
        n_jobs=2,
        random_state=42
    )),
    ("svm", SGDClassifier(
        loss="modified_huber",
        n_jobs=2,
        random_state=42
    ))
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
