from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


class KMeansControlClusterer:
    def __init__(self, n_clusters=2, random_state=42, n_init=10):
        self.__clusterer = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=n_init,
        )

    def fit_predict(self, embeddings):
        return self.__clusterer.fit_predict(normalize(embeddings))
