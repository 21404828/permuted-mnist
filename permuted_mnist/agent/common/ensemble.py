from typing import (
    List,
    Tuple
)

import logging
import time

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

import numpy as np

logger = logging.getLogger(__file__)

class ConfidenceEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, clf1: Pipeline, clf2: Pipeline, train_threshold: float = 0.88, predict_threshold: float = 0.55) -> None:
        self.clf1 = clf1
        self.clf2 = clf2
        self.train_threshold = train_threshold
        self.predict_threshold = predict_threshold

    def fit(self, X, y):
        self.clf1.fit(X, y)

        # pred = self.clf1.predict(X)
        # clf1_wrong_mask = pred != y

        # self.clf2.fit(X[clf1_wrong_mask], y[clf1_wrong_mask])

        proba1 = np.max(self.clf1.predict_proba(X), axis=1)
        low_confidence_mask = proba1 < self.train_threshold

        while np.sum(low_confidence_mask.astype(int)) < 5:
            self.train_threshold += 0.01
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
        
class WaterfallEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, waterfall: List[Tuple[Pipeline, float | bool, float]]) -> None:
        self.waterfall = waterfall

    def fit(self, X, y):

        for i, (clf, confidence_threshold, _) in enumerate(self.waterfall):
            logger.debug(f"Fitting estimator {i} on {str(X.shape[0])} samples")

            clf.fit(X, y)
         
            if confidence_threshold is True:
                low_confidence_mask = np.ones(X.shape[0]).astype(bool)
            elif confidence_threshold is False:
                logger.debug("Predicting")
                pred = clf.predict(X)
                low_confidence_mask = (pred != y)
            else:    
                logger.debug("Predicting")
                pred = clf.predict(X)
                logger.debug("Evaluating confidence")
                confidence = np.max(clf.predict_proba(X), axis=1)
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
