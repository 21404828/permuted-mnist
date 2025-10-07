from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from .protocol import Agent
from .common import (
    Downsampler,
    Subsampler
)

model = Pipeline([
    ("feature_map", RBFSampler(
        gamma=0.02,
        n_components=3500, 
        random_state=42
    )),
    ("svm", SGDClassifier(
        loss="modified_huber",
        n_jobs=2,
        random_state=42
    ))
])

RBFSVMAgent = Agent.from_sklearn(model)
"""Like the NystroemSVMAgent, this is an approximation of an SVM. The gaussian kernel used here performs worst than the polynomial so it was given up."""
