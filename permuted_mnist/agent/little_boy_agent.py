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

from .protocol import make_sklearn_agent

logger = logging.getLogger(__file__)

def chain_masks(*masks: np.ndarray) -> np.ndarray:

    combined_mask = np.ones(masks[0].shape[0], dtype=bool)

    for mask in masks:
        combined_mask[combined_mask] = mask

    return combined_mask

class LittleBoyClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        random_state: Optional[int] = None,
        gaussian_confidence_threshold: float = 0.9,
        polynomial_confidence_threshold: float = 0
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
        self.knn = KNeighborsClassifier(
            n_neighbors=5,
        )
        self.random_state = random_state
        self.gaussian_confidence_threshold = gaussian_confidence_threshold
        self.polynomial_confidence_threshold = polynomial_confidence_threshold

    def fit(self, X, y):
        reduced_X = self.pca.fit_transform(X)

        gaussian_reduced_X = self.gaussian_feature_map.fit_transform(reduced_X.copy())
        self.gaussian_sgd.fit(gaussian_reduced_X, y)

        gaussian_confidence = self.gaussian_sgd.predict_proba(gaussian_reduced_X)
        gaussian_low_confidence_mask = np.max(gaussian_confidence, axis=1) < self.gaussian_confidence_threshold
        # gaussian_low_confidence_mask = np.ones(reduced_X.shape[0], dtype=bool)

        if np.any(gaussian_low_confidence_mask):
            polynomial_reduced_X = self.polynomial_feature_map.fit_transform(reduced_X[gaussian_low_confidence_mask])
            self.polynomial_sgd.fit(polynomial_reduced_X, y[gaussian_low_confidence_mask])

            polynomial_confidence = self.polynomial_sgd.predict_proba(polynomial_reduced_X)
            # polynomial_low_confidence_mask = np.max(polynomial_confidence, axis=1) < self.polynomial_confidence_threshold
            polynomial_low_confidence_mask = np.ones(reduced_X.shape[0], dtype=bool)

            if self.polynomial_confidence_threshold > 0 and np.any(polynomial_low_confidence_mask):
                self.knn.fit(
                    X[gaussian_low_confidence_mask][polynomial_low_confidence_mask],
                    y[gaussian_low_confidence_mask][polynomial_low_confidence_mask]
                )

    def predict(self, X):
        y = np.full(shape=X.shape[0], fill_value=-1)
        reduced_X = self.pca.transform(X)

        gaussian_reduced_X = self.gaussian_feature_map.transform(reduced_X.copy())
        gaussian_confidence = self.gaussian_sgd.predict_proba(gaussian_reduced_X)
        gaussian_low_confidence_mask = np.max(gaussian_confidence, axis=1) < self.gaussian_confidence_threshold
        y[~gaussian_low_confidence_mask] = self.gaussian_sgd.predict(gaussian_reduced_X[~gaussian_low_confidence_mask])

        if np.any(gaussian_low_confidence_mask):
            polynomial_reduced_X = self.polynomial_feature_map.transform(reduced_X[gaussian_low_confidence_mask])
            polynomial_confidence = self.polynomial_sgd.predict_proba(polynomial_reduced_X)
            polynomial_low_confidence_mask = np.max(polynomial_confidence, axis=1) < self.polynomial_confidence_threshold
            y[chain_masks(gaussian_low_confidence_mask, ~polynomial_low_confidence_mask)] = \
            self.polynomial_sgd.predict(polynomial_reduced_X[~polynomial_low_confidence_mask])

            if self.polynomial_confidence_threshold > 0 and np.any(polynomial_low_confidence_mask):
                y[chain_masks(gaussian_low_confidence_mask, polynomial_low_confidence_mask)] = \
                    self.knn.predict(X[gaussian_low_confidence_mask][polynomial_low_confidence_mask])
                
        return y


class LittleBoyIIIClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        random_state: Optional[int] = None,
        gaussian_confidence_threshold: float = 0.9,
    ) -> None:
        self.pca = PCA(n_components=75, random_state=random_state)
        self.gaussian_feature_map = RBFSampler(
            gamma=0.02,
            n_components=3500,
            random_state=random_state
        )
        self.gaussian_sgd = SGDClassifier(
            loss="modified_huber",
            n_jobs=2,
            random_state=random_state
        )
        self.svm = SVC(
            kernel="poly",
            cache_size=3000,
        )
        self.knn = KNeighborsClassifier(
            n_neighbors=5,
        )
        self.random_state = random_state
        self.gaussian_confidence_threshold = gaussian_confidence_threshold

    def fit(self, X, y):
        reduced_X = self.pca.fit_transform(X)

        gaussian_reduced_X = self.gaussian_feature_map.fit_transform(reduced_X.copy())
        self.gaussian_sgd.fit(gaussian_reduced_X, y)

        gaussian_confidence = self.gaussian_sgd.predict_proba(gaussian_reduced_X)
        gaussian_low_confidence_mask = np.max(gaussian_confidence, axis=1) < self.gaussian_confidence_threshold

        if np.any(gaussian_low_confidence_mask):
            self.svm.fit(reduced_X[gaussian_low_confidence_mask], y[gaussian_low_confidence_mask])



    def predict(self, X):
        y = np.full(shape=X.shape[0], fill_value=-1)
        reduced_X = self.pca.transform(X)

        gaussian_reduced_X = self.gaussian_feature_map.transform(reduced_X.copy())
        gaussian_confidence = self.gaussian_sgd.predict_proba(gaussian_reduced_X)
        gaussian_low_confidence_mask = np.max(gaussian_confidence, axis=1) < self.gaussian_confidence_threshold
        y[~gaussian_low_confidence_mask] = self.gaussian_sgd.predict(gaussian_reduced_X[~gaussian_low_confidence_mask])

        if np.any(gaussian_low_confidence_mask):
            y[gaussian_low_confidence_mask] = self.svm.predict(reduced_X[gaussian_low_confidence_mask])
                
        return y


model = LittleBoyClassifier()

LittleBoyAgent = make_sklearn_agent(model)