from sklearn.svm import SVC
from imblearn.pipeline import Pipeline
from sklearn.decomposition import KernelPCA, PCA
from sklearn.preprocessing import StandardScaler

from .protocol import Agent
from .common import (
    Downsampler,
    Subsampler
)

model = Pipeline([
    ("pca", PCA(n_components=75, random_state=42)),
    # ("subsampler", Subsampler(subsample_size=30000, random_state=42)),
    # ("sownsampler", Downsampler(downsample_size=18)),
    ("svm", SVC(
        kernel="poly",
        cache_size=3000,
        # C=10,
        # gamma=0.1,
        random_state=42
    ))
])


SVMAgent = Agent.from_sklearn(model)
"""Base SVM agent using a polynomial kernel.

Now starting of with a PCA, which, frustratingly, performs better than subsampling or downsampling."""