from sklearn.kernel_approximation import Nystroem, RBFSampler, PolynomialCountSketch
from sklearn.linear_model import SGDClassifier
# from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from .protocol import Agent
from .common import (
    Downsampler,
    Subsampler,
    RotationAugmenter,
    TranslationAugmenter
)

# Already optimized but far worse than polynomial kernel
# model = Pipeline([
#     ("feature_map", Nystroem(
#         kernel="rbf",
#         gamma=0.02,
#         n_components=2000, 
#         n_jobs=2,
#         random_state=42
#     )),
#     ("svm", SGDClassifier(
#         loss="hinge",
#         max_iter=1000,
#         n_jobs=2,
#         random_state=42
#     ))
# ])

model = Pipeline([
    ("pca", PCA(n_components=75, random_state=42)),
    ("feature_map", Nystroem(
        kernel="polynomial",
        gamma=0.02,
        degree=3,
        n_components=3500, 
        n_jobs=2,
        random_state=42
    )),
    ("svm", SGDClassifier(
        loss="modified_huber",
        n_jobs=2,
        random_state=42
    ))
])

NystroemSVMAgent = Agent.from_sklearn(model)
"""An agent that uses a polynomial feature map and SGD classifier to approximate a quicker SVM.

Now starting of with a linear PCA (which I do not understand why it performs better when placed before the feature map).

The feature map uses the Nystroem algorithm to approximate a polynomial kernel. Its parameters have been optimized.
The `n_components` perform best at around 3500, but great results are obtained at 3000, and decent ones from 1000.

The SGD classifier uses the modified_huber loss, which is a variant of the hinge loss (SVM). It was originaly tested to
do soft voting from an ensemble of classifiers, but was kept because it simply performs better than the hinge loss.

Feature reduction is unecessary since this classifier is fast enough.

Feature augmentation strangely leads to worst performance, probably due to the shuffled nature of the dataset ?
"""
