from typing import (
    Optional,
    overload,
    Tuple,
)

import numpy as np

from skimage.transform import resize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

def downsample(
    X: np.ndarray,
    downsample_size: int = 14
) -> np.ndarray:
    """Resizes images to a lower resolution.
    
    Intended to reduce feature size and speed up training.
    """
    return np.array([
        resize(
            x.reshape(28, 28),
            (downsample_size, downsample_size),
            anti_aliasing=True
        ).flatten()
        for x in X
    ])

class Downsampler(BaseEstimator, TransformerMixin):
    """Resizes images to a lower resolution.
    
    Intended to reduce feature size and speed up training.

    Implemented as a sklearn Transformer to use in Pipelines.
    """

    downsample_size: Optional[int] 

    def __init__(self, downsample_size: Optional[int] = None) -> None:
        super().__init__()

        self.downsample_size = downsample_size

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    @overload
    def transform(self, X: np.ndarray) -> np.ndarray:
        ...

    @overload
    def transform(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ...

    def transform(self, X: np.ndarray, y: Optional[np.ndarray] = None):

        if self.downsample_size is not None:
            X = downsample(X, self.downsample_size)

        if y is not None:
            return X, y
        else:
            return X

def subsample(
    X: np.ndarray, 
    y: np.ndarray, 
    subsample_size: int = 10000,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Selects a subsample from a train dataset. Uses stratification to preserve classes distribution.
    
    Intended to reduce sample size and speed up training.
    """

    X_subset, _, y_subset, _ = train_test_split(
        X,
        y,
        train_size=subsample_size,
        stratify=y,
        random_state=random_state
    )

    return X_subset, y_subset

class Subsampler(BaseEstimator):
    """Selects a subsample from a train dataset. Uses stratification to preserve classes distribution.
    
    Intended to reduce sample size and speed up training.

    Implemented as a sklearn Estimator to use in a Pipeline. **Requires imblearn for fit_transform() support.**
    """
    def __init__(self, subsample_size: Optional[int] = None, random_state: Optional[int] = None) -> None:
        self.subsample_size = subsample_size
        self.random_state = random_state
    
    def fit_resample(self, X: np.ndarray, y: np.ndarray):
        n_samples = X.shape[0]
        
        if self.subsample_size is None or self.subsample_size >= n_samples:
            return X, y
        
        X, y = subsample(X, y, subsample_size=self.subsample_size, random_state=self.random_state)

        return X, y
