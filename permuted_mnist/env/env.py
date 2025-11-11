"""
Simplified Permuted MNIST Environment for Supervised Learning
"""
from typing import (
    Optional,
    NamedTuple,
)

import numpy as np

from .data_loader import (
    DataLoader,
    Dataset
)

class Task(NamedTuple):
    X_train: np.ndarray
    y_train: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray

    label_permutation: Optional[np.ndarray] = None
    pixel_permutation: Optional[np.ndarray] = None
    

class Env():
    """Environment for supervised meta-learning on permuted MNIST"""

    def __init__(
        self,
        n_tasks: int = 1,
        seed: Optional[int] = None,
        permute_labels: bool = True,
        permute_pixels: bool = True,
        n_samples: Optional[int] = None
    ):
        self.n = n_tasks
        self.i = 0
        self.rng = np.random.RandomState(seed)

        if n_samples is None:
            self.data = DataLoader().sample
        else:
            self.data = DataLoader().subsamble(n_samples, seed=seed)

        self.permute_labels = permute_labels
        self.permute_pixels = permute_pixels

    @staticmethod
    def _permute(X: np.ndarray, permutation: np.ndarray) -> np.ndarray:
        shape = X.shape
        
        if np.prod(shape[1:]) == permutation.shape[0]:
            X_flat = X.reshape(shape[0], -1)
            X_permuted = X_flat[:, permutation]
            return X_permuted.reshape(shape)
        elif np.prod(shape) == permutation.shape[0]:
            X_flat = X.reshape(1, -1)
            X_permuted = X_flat[permutation]
            return X_permuted.reshape(shape)
        else:
            raise ValueError(f"Incompatible permutation and array shapes")

    def make_task(self):
        train_indices = self.rng.permutation(self.data.train_size)
        test_indices = self.rng.permutation(self.data.test_size)

        train_images = self.data.train_images[train_indices]
        train_labels = self.data.train_labels[train_indices]
        test_images = self.data.test_images[test_indices]
        test_labels = self.data.test_labels[test_indices]

        if self.permute_labels:
            label_permutation = self.rng.permutation(10)
            train_labels = label_permutation[train_labels]
            test_labels = label_permutation[test_labels]
        else:
            label_permutation = None

        if self.permute_pixels:
            pixel_permutation = self.rng.permutation(28 * 28)
            train_images = self._permute(train_images, pixel_permutation)
            test_images = self._permute(test_images, pixel_permutation)
        else:
            pixel_permutation = None

        return Task(
            X_train=train_images,
            y_train=train_labels,
            X_test=test_images,
            y_test=test_labels,
            pixel_permutation=pixel_permutation,
            label_permutation=label_permutation,
        )

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= self.n:
            raise StopIteration
        
        self.i += 1

        return self.make_task()

