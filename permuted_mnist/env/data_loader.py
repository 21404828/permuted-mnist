from typing import (
    Optional,
    NamedTuple,
    Tuple,
    List
)

import os
import re
import math

import numpy as np

import skimage

from sklearn.model_selection import train_test_split


class Dataset(NamedTuple):
    train_images: np.ndarray
    train_labels: np.ndarray

    test_images: np.ndarray
    test_labels: np.ndarray

    train_size: int
    test_size: int


class DataLoader():
    def __init__(self) -> None:
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

        self.train_images = np.load(os.path.join(
            data_dir, "mnist_train_images.npy")).astype(np.uint8)
        self.train_labels = np.load(os.path.join(
            data_dir, "mnist_train_labels.npy")).astype(np.uint8)
        self.test_images = np.load(os.path.join(
            data_dir, "mnist_test_images.npy")).astype(np.uint8)
        self.test_labels = np.load(os.path.join(
            data_dir, "mnist_test_labels.npy")).astype(np.uint8)

        self.train_size = self.train_images.shape[0]
        self.test_size = self.test_images.shape[0]

    @property
    def sample(self):
        return Dataset(
            train_images=self.train_images,
            train_labels=self.train_labels,
            train_size=self.train_size,
            test_images=self.test_images,
            test_labels=self.test_labels,
            test_size=self.test_size
        )

    def subsamble(self, n: Optional[int] = None, seed: Optional[int] = None) -> Dataset:
        if n is None or n >= self.train_size:
            return self.sample
        
        n_train = max(0, min(n, self.train_size))
        n_test = max(0, math.ceil(n_train / self.train_size * self.test_size))

        train_images, _, train_labels, _ = train_test_split(
            self.train_images, 
            self.train_labels, 
            train_size=n_train, 
            stratify=self.train_labels, 
            shuffle=True, 
            random_state=seed
        )

        test_images, _, test_labels, _ = train_test_split(
            self.test_images, 
            self.test_labels, 
            train_size=n_test, 
            stratify=self.test_labels, 
            shuffle=True, 
            random_state=seed
        )

        return Dataset(
            train_images=train_images,
            train_labels=train_labels,
            test_images=test_images,
            test_labels=test_labels,
            train_size=n_train,
            test_size=n_test
        )

    def save(self, dir: str = os.getcwd(), n: int = 1):
        indices = np.random.choice(self.test_size, n)
        images = self.test_images[indices]
        labels = self.test_labels[indices]

        for label, image in zip(labels, images):
            skimage.io.imsave(os.path.join(
                dir, f"{label}-{str(hash(str(image)))}.png"), image)

    def load(self, dir_or_file: str = os.getcwd()) -> Tuple[List[str], np.ndarray, np.ndarray]:
        if os.path.isfile(dir_or_file):
            file = dir_or_file

            if match := re.search(r"^(\d)-.+.png$", file):
                label = int(match[1])
            else:
                raise ValueError(
                    f"{file} not recognized as an extracted image")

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
                raise ValueError(
                    f"{dir_or_file} doesn't seem to contain any extracted images")

            return files, np.array(images), np.array(labels)
