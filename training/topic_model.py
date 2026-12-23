import csv
from pathlib import Path

from clustering.dbscan import DBSCANClusterer
from clustering.hdbscan import HDBSCANClusterer
from clustering.kmeans import KMeansControlClusterer
from clustering.service import MessageClusterer
from training.topic_models.bertopic_model import BERTopicModel
from training.topic_models.lda_model import LDATopicModel


DATASET_PATH = Path(__file__).resolve().parents[1] / "training_data" / "my_spam_dataset.csv"
METHOD = "cluster"  # cluster, bertopic, or lda
ALGORITHM = "dbscan"  # dbscan, kmeans, or hdbscan
KMEANS_CLUSTERS = 2
LDA_TOPICS = 10
EMBEDDING = "all-minilm-l6-v2"
FASTTEXT_MODEL_PATH: Path | None = None


def load_messages(dataset_path):
    with Path(dataset_path).open(encoding="utf-8", newline="") as dataset:
        return [
            row["text"]
            for row in csv.DictReader(dataset)
            if row["labels"] == "1"
        ]


def main():
    messages = load_messages(DATASET_PATH)
    topic_terms = {}

    if METHOD == "lda":
        model = LDATopicModel(n_topics=LDA_TOPICS)
        clusters = model.fit_predict(messages)
        topic_terms = model.get_topic_terms()
    elif METHOD == "bertopic":
        if EMBEDDING == "fasttext":
            raise ValueError("BERTopic currently requires a Sentence Transformers embedding.")
        model = BERTopicModel(embedding=EMBEDDING)
        clusters = model.fit_predict(messages)
    elif METHOD == "cluster":
        if ALGORITHM == "kmeans":
            algorithm = KMeansControlClusterer(n_clusters=KMEANS_CLUSTERS)
        elif ALGORITHM == "hdbscan":
            algorithm = HDBSCANClusterer()
        elif ALGORITHM == "dbscan":
            algorithm = DBSCANClusterer()
        else:
            raise ValueError(f"Unknown clustering algorithm: {ALGORITHM!r}")
        clusters = MessageClusterer(
            algorithm,
            embedding=EMBEDDING,
            fasttext_model_path=FASTTEXT_MODEL_PATH,
        ).cluster_messages(messages)
    else:
        raise ValueError(f"Unknown topic modeling method: {METHOD!r}")

    print("=== Clustered Topics ===")
    for cluster_id, cluster_messages in clusters.items():
        if cluster_id == -1:
            print("\n[Noise / Outliers]:")
        else:
            print(f"\nTopic {cluster_id}:")
        if cluster_id in topic_terms:
            print("  Keywords:", ", ".join(topic_terms[cluster_id]))
        for message in cluster_messages:
            print("  •", message)


if __name__ == "__main__":
    main()
