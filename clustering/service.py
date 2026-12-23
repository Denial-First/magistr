from collections import defaultdict
from typing import Protocol

from .dbscan import DBSCANClusterer
from .embeddings import create_encoder


class ClusteringAlgorithm(Protocol):
    def fit_predict(self, embeddings): ...


class MessageClusterer:
    def __init__(
        self,
        algorithm=None,
        embedding="all-minilm-l6-v2",
        fasttext_model_path=None,
        encoder=None,
    ):
        self.__encoder = encoder or create_encoder(
            embedding,
            fasttext_model_path=fasttext_model_path,
        )
        self.__algorithm = algorithm or DBSCANClusterer()

    def cluster_messages(self, messages):
        if not messages:
            return {}

        embeddings = self.__encoder.encode(messages)
        labels = self.__algorithm.fit_predict(embeddings)

        clusters = defaultdict(list)
        for message, label in zip(messages, labels):
            clusters[int(label)].append(message)
        return dict(clusters)

    def largest_cluster(self, messages):
        clusters = self.cluster_messages(messages)
        if not clusters:
            return []

        largest_label = max(clusters, key=lambda label: len(clusters[label]))
        return clusters[largest_label]
