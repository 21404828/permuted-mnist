from __future__ import annotations
from typing import (
    Optional,
    Tuple
)

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.linear_model import SGDClassifier
from sklearn.decomposition import PCA

def preprocess(X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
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

class LittleBoyClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        random_state: Optional[int] = None,
        gaussian_confidence_threshold: float = 0.9,
    ) -> None:
        self.pca = PCA(n_components=75, random_state=random_state)
        self.polynomial_feature_map = Nystroem(
            kernel="polynomial",
            gamma=0.02,
            degree=3,
            n_components=3500,
            n_jobs=2,
            random_state=random_state
        )
        self.gaussian_feature_map = RBFSampler(
            gamma=0.02,
            n_components=4500,
            random_state=random_state
        )
        self.polynomial_sgd = SGDClassifier(
            loss="modified_huber",
            n_jobs=2,
            random_state=random_state
        )
        self.gaussian_sgd = SGDClassifier(
            loss="modified_huber",
            n_jobs=2,
            random_state=random_state
        )
        self.random_state = random_state
        self.gaussian_confidence_threshold = gaussian_confidence_threshold

    def fit(self, X, y):
        X, y = preprocess(X, y)

        reduced_X = self.pca.fit_transform(X)

        gaussian_reduced_X = self.gaussian_feature_map.fit_transform(reduced_X.copy())
        self.gaussian_sgd.fit(gaussian_reduced_X, y)

        gaussian_confidence = self.gaussian_sgd.predict_proba(gaussian_reduced_X)
        gaussian_low_confidence_mask = np.max(gaussian_confidence, axis=1) < self.gaussian_confidence_threshold

        if np.any(gaussian_low_confidence_mask):
            polynomial_reduced_X = self.polynomial_feature_map.fit_transform(reduced_X[gaussian_low_confidence_mask])
            self.polynomial_sgd.fit(polynomial_reduced_X, y[gaussian_low_confidence_mask])

    def predict(self, X):
        X = preprocess(X)

        y = np.full(shape=X.shape[0], fill_value=-1)
        reduced_X = self.pca.transform(X)

        gaussian_reduced_X = self.gaussian_feature_map.transform(reduced_X.copy())
        gaussian_confidence = self.gaussian_sgd.predict_proba(gaussian_reduced_X)
        gaussian_low_confidence_mask = np.max(gaussian_confidence, axis=1) < self.gaussian_confidence_threshold
        y[~gaussian_low_confidence_mask] = self.gaussian_sgd.predict(gaussian_reduced_X[~gaussian_low_confidence_mask])

        if np.any(gaussian_low_confidence_mask):
            polynomial_reduced_X = self.polynomial_feature_map.transform(reduced_X[gaussian_low_confidence_mask])
            y[gaussian_low_confidence_mask] = self.polynomial_sgd.predict(polynomial_reduced_X)
                
        return y

class Agent():
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.reset()

    def reset(self):
        self.model = LittleBoyClassifier(**self.kwargs)

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)
