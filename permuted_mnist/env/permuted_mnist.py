"""
Simplified Permuted MNIST Environment for Supervised Learning
"""
from typing import (
    Optional,
    NamedTuple,
    Tuple,
    List
)

import os
import re

import numpy as np

import skimage

class Task(NamedTuple):
    X_train: np.ndarray
    y_train: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray

    label_permutation: Optional[np.ndarray] = None
    pixel_permutation: Optional[np.ndarray] = None

class DataLoader():
    def __init__(self) -> None:
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

        self.train_images = np.load(os.path.join(data_dir, "mnist_train_images.npy")).astype(np.uint8)
        self.train_labels = np.load(os.path.join(data_dir, "mnist_train_labels.npy")).astype(np.uint8)
        self.test_images = np.load(os.path.join(data_dir, "mnist_test_images.npy")).astype(np.uint8)
        self.test_labels = np.load(os.path.join(data_dir, "mnist_test_labels.npy")).astype(np.uint8)

        self.train_size = self.train_images.shape[0]
        self.test_size = self.test_images.shape[0]

    def save(self, dir: str = os.getcwd(), n: int = 1):
        indices = np.random.choice(self.test_size, n)
        images = self.test_images[indices]
        labels = self.test_labels[indices]

        for label, image in zip(labels, images):
            skimage.io.imsave(os.path.join(dir, f"{label}-{str(hash(str(image)))}.png"), image)

    def load(self, dir_or_file: str = os.getcwd()) -> Tuple[List[str], np.ndarray, np.ndarray]:
        if os.path.isfile(dir_or_file):
            file = dir_or_file

            if match := re.search(r"^(\d)-.+.png$", file):
                label = int(match[1])
            else:
                raise ValueError(f"{file} not recognized as an extracted image")
            
            image = skimage.io.imread(file)

            return [file], np.array([image]), np.array([label])
        else:
            files = []
            labels = []
            images = []

            for file in os.listdir(dir_or_file):
                if match := re.search(r"^(\d)-.+.png$", file):
                    label = int(match[1])
                    image = skimage.io.imread(file)

                    files.append(file)
                    labels.append(label)
                    images.append(image)

            if not images:
                raise ValueError(f"{dir_or_file} doesn't seem to contain any extracted images")
            
            return files, np.array(images), np.array(labels)

    

class Env():
    """Environment for supervised meta-learning on permuted MNIST"""

    def __init__(
        self,
        n: int = 1,
        seed: Optional[int] = None,
        permute_labels: bool = True,
        permute_pixels: bool = True
    ):
        self.n = n
        self.i = 0
        self.rng = np.random.RandomState(seed)

        self.data = DataLoader()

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

    def _make_task(self):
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

        return self._make_task()


    def evaluate(self, predictions: np.ndarray, true_labels: np.ndarray) -> float:
        return np.mean(predictions == true_labels)


