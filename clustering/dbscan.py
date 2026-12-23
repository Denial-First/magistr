# from sklearn.cluster import DBSCAN
#
#
# class DBSCANClusterer:
#     def __init__(self, eps=0.7, min_samples=3):
#         self.__clusterer = DBSCAN(
#             eps=eps,
#             min_samples=min_samples,
#             metric="cosine",
#         )
#
#     def fit_predict(self, embeddings):
#         return self.__clusterer.fit_predict(embeddings)


from sklearn.cluster import DBSCAN


class DBSCANClusterer:
    def __init__(
        self,
        eps=0.4,
        min_samples=8,
    ):
        self.__clusterer = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="cosine",
        )

    def fit_predict(self, embeddings):
        return self.__clusterer.fit_predict(
            embeddings
        )
