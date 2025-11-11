from __future__ import annotations

from typing import (
    Protocol,
    runtime_checkable,
    Type,
    Dict,
    Any,
    overload,
    Optional,
    Tuple
)

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.base import clone

@runtime_checkable
class Agent(Protocol):
    """The Agent Protocol imposed by ML Arena."""

    def __init__(self, **kwargs):
        ...

    def reset(self):
        """Reset the agent for a new task/simulation"""
        raise NotImplementedError

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the agent on the provided data

        Args:
            X_train: Training images (N, 28, 28) or (N, 784)
            y_train: Training labels (N, 1) or (N,)
        """
        raise NotImplementedError

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make random predictions on test data

        Args:
            X_test: Test images (N, 28, 28) or (N, 784)

        Returns:
            Random class labels (N,)
        """
        raise NotImplementedError

def make_sklearn_agent(model: Pipeline) -> Type[Agent]:
    """A class factory producing Agent classes from sklearn models."""

    class ModelAgent(Agent):
        kwargs: Dict[str, Any]
        model: Pipeline

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.reset()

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

        def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
            X_test = self._preprocess(X_test)

            return self.model.predict_proba(X_test)
        
    return ModelAgent
