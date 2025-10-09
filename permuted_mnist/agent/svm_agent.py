from sklearn.svm import SVC
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from .protocol import make_sklearn_agent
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
        random_state=42
    ))
])


SVMAgent = make_sklearn_agent(model)
"""Base SVM agent using a polynomial kernel.

Now starting of with a PCA, which, frustratingly, performs better than subsampling or downsampling."""