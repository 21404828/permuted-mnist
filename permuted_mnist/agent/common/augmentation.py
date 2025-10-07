from typing import (
    Tuple,
    Optional,
    overload,
    Tuple,
    List
)

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from scipy.ndimage import rotate, shift

def augment_rotations(X: np.ndarray, y: np.ndarray, delta: float = 5):
    """Augments a train dataset with rotated variants of train samples.
    
    Intended to boost accuracy.
    """
    augmented_X = []
    augmented_y = []

    for image, label in zip(X, y):
        augmented_X.append(image)
        augmented_y.append(label)

        angle = np.random.uniform(-delta, delta)

        augmented_X.append(
            rotate(image.reshape(28, 28), angle, reshape=False, mode="constant", cval=0).flatten()
        )
        augmented_y.append(label)

    return np.array(augmented_X), np.array(augmented_y)

def augment_translations(X: np.ndarray, y: np.ndarray, delta: int = 2):
    """Augments a train dataset with translated variants of train samples.
    
    Intended to boost accuracy.
    """
    augmented_X = []
    augmented_y = []

    for image, label in zip(X, y):
        augmented_X.append(image)
        augmented_y.append(label)

        random_shift = np.random.choice(np.arange(0, delta + 1), 2)

        augmented_X.append(
            shift(image.reshape(28, 28), tuple(random_shift), mode="constant", cval=0).flatten()
        )
        augmented_y.append(label)

    return np.array(augmented_X), np.array(augmented_y)

class RotationAugmenter(BaseEstimator):
    """Augments a train dataset with rotated variants of train samples.
    
    Intended to boost accuracy.

    Implemented as a sklearn Transformer to use directly with a Pipeline **, requires imblearn Pipeline**.
    """
    def __init__(self, rotation: Optional[float] = 5.) -> None:
        self.rotation = rotation
    
    def fit_resample(self, X: np.ndarray, y: np.ndarray):
        if self.rotation:
            X, y = augment_rotations(X, y, delta=self.rotation)

        return X, y

class TranslationAugmenter(BaseEstimator):
    """Augments a train dataset with translated variants of train samples.
    
    Intended to boost accuracy.

    Implemented as a sklearn Transformer to use directly with a Pipeline **, requires imblearn Pipeline**.
    """
    def __init__(self, translation: Optional[int] = 2) -> None:
        self.translation = translation
    
    def fit_resample(self, X: np.ndarray, y: np.ndarray):
        if self.translation:
            X, y = augment_translations(X, y, delta=self.translation)

        return X, y
