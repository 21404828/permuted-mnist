from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier

from .protocol import make_sklearn_agent


model = Pipeline([
    ("pca", PCA(n_components=75, random_state=42)),
    ("boosting", HistGradientBoostingClassifier(
        random_state=42,
        learning_rate=0.19,
        max_iter=150,
        l2_regularization=0.01,
    )),
])

BoostingAgent = make_sklearn_agent(model)
