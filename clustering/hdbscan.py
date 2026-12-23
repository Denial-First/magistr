import numpy as np
from hdbscan import HDBSCAN

from .reduction import make_umap


class HDBSCANClusterer:
    def __init__(
        self,
        min_cluster_size=12,
        min_samples=1,
        random_state=42,
    ):
        self.__reducer = make_umap(random_state)
        self.__clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
        )

    def fit_predict(self, embeddings):
        if len(embeddings) < 3:
            return np.full(len(embeddings), -1, dtype=int)

        return self.fit_predict_reduced(self.__reducer.fit_transform(embeddings))

    def fit_predict_reduced(self, vectors):
        """Cluster UMAP vectors shared across parameter trials."""
        return self.__clusterer.fit_predict(vectors)
