from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from .protocol import make_sklearn_agent

model = Pipeline([
    ("pca", PCA(n_components=75)),
    ("feature_map", Nystroem(
        kernel="polynomial",
        gamma=0.02,
        degree=3,
        n_components=2500, # 3500 for best results, but blows up the 1 minute deadline (on the CI machine, runs just fine in ~25s on mine)
        n_jobs=2,
    )),
    ("svm", SGDClassifier(
        loss="modified_huber",
        n_jobs=2,
    ))
])

NystroemSVMAgent = make_sklearn_agent(model)
