
from typing import Literal

import numpy as np

from clustering.embeddings import SENTENCE_TRANSFORMER_MODELS
from clustering.reduction import make_umap


class BERTopicModel:
    def __init__(
        self,
        embedding="paraphrase-multilingual-minilm-l12-v2",
        min_topic_size=10,
        random_state=42,
        precomputed_embeddings=False,
    ):
        embedding_model = SENTENCE_TRANSFORMER_MODELS.get(embedding)
        if embedding_model is None and not (embedding == "fasttext" and precomputed_embeddings):
            raise ValueError(
                f"Unsupported BERTopic embedding: {embedding}"
            )

        from bertopic import BERTopic

        self.__model = BERTopic(
            language="multilingual",
            embedding_model=(
                None
                if precomputed_embeddings
                else embedding_model
            ),
            min_topic_size=min_topic_size,
            umap_model=make_umap(random_state),
            verbose=False,
        )

    def fit_predict(self, documents, embeddings=None):
        if not documents:
            return np.array([], dtype=int)

        topics, _ = self.__model.fit_transform(
            documents,
            embeddings=embeddings,
        )

        return np.asarray(topics, dtype=int)

    def get_topic_terms(self, top_n=10):
        return {
            topic: [
                word for word, _ in terms[:top_n]
                if word
            ]
            for topic, terms in (
                self.__model.get_topics().items()
            )
            if topic != -1
        }

    def save(self, path, serialization: Literal["safetensors", "pickle", "pytorch"] = "safetensors"):
        self.__model.save(
            path,
            serialization=serialization,
        )


# from collections import defaultdict
#
# from clustering.embeddings import SENTENCE_TRANSFORMER_MODELS
#
#
# class BERTopicModel:
#     def __init__(
#         self,
#         embedding="all-minilm-l6-v2",
#         min_topic_size=3,
#         random_state=None,
#         precomputed_embeddings=False,
#     ):
#         try:
#             embedding_model = SENTENCE_TRANSFORMER_MODELS[embedding]
#         except KeyError as error:
#             raise ValueError(
#                 f"BERTopic requires a Sentence Transformers embedding; "
#                 f"unsupported model: {embedding}"
#             ) from error
#
#         from bertopic import BERTopic
#
#         options = {}
#         if random_state is not None:
#             from umap import UMAP
#
#             options["umap_model"] = UMAP(
#                 n_neighbors=15, n_components=5, min_dist=0.0,
#                 metric="cosine", random_state=random_state, init="random",
#             )
#
#         self.__model = BERTopic(
#             language="multilingual",
#             embedding_model=None if precomputed_embeddings else embedding_model,
#             min_topic_size=min_topic_size,
#             verbose=False,
#             **options,
#         )
#
#     def fit_predict(self, documents, embeddings=None):
#         if not documents:
#             return {}
#
#         topics, _ = self.__model.fit_transform(documents, embeddings=embeddings)
#         grouped_documents = defaultdict(list)
#         for document, topic in zip(documents, topics):
#             grouped_documents[int(topic)].append(document)
#         return dict(grouped_documents)
#
#     def get_topic_terms(self, top_n=10):
#         return {
#             topic: [word for word, _ in terms[:top_n] if word]
#             for topic, terms in self.__model.get_topics().items()
#             if topic != -1
#         }
#
#     def save(self, path, serialization="safetensors"):
#         self.__model.save(
#             path,
#             serialization=serialization,
#         )
