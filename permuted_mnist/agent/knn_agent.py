from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from .protocol import make_sklearn_agent


model = Pipeline([
    ("pca", PCA(n_components=75, random_state=42)),
    # ("nca", NeighborhoodComponentsAnalysis(n_components=25)), # Way too slow
    ("knn", KNeighborsClassifier(
        metric="cosine",
        n_neighbors=3,
    )),
])

KNNAgent = make_sklearn_agent(model)
