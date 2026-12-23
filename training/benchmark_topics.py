"""Benchmark topic models and save assignments and representative examples."""

from functools import partial

import joblib
import numpy as np

from training.benchmark_metrics import (
    build_topic_summary,
    cluster_scores,
    save_topic_summary,
    topic_coherence_npmi,
    write_cluster_assignments,
)
from training.benchmark_timing import timed_topic_fit


def evaluate_topic(name, rows, directory, *, seed, n_topics, silhouette_sample_size, vectors=None, embedding=None):
    messages = [row["text"] for row in rows]
    truth = [row["topic"] for row in rows]
    if name == "lda":
        from training.topic_models.lda_model import LDATopicModel

        make_model = partial(LDATopicModel, n_topics=n_topics, random_state=seed)
    elif name == "bertopic":
        from training.topic_models.bertopic_model import BERTopicModel

        if vectors is None:
            raise ValueError("BERTopic requires precomputed embeddings for this benchmark.")
        make_model = partial(
            BERTopicModel, embedding=embedding, random_state=seed,
            precomputed_embeddings=True, min_topic_size=10,
        )
    else:
        raise ValueError(f"Unknown topic model: {name}")

    model, labels, timings = timed_topic_fit(name, make_model, messages, vectors)
    labels = np.asarray(labels, dtype=int)
    if labels.shape != (len(messages),):
        raise ValueError(f"Expected {len(messages)} labels, got {labels.shape}.")

    if name == "lda":
        joblib.dump(model, directory / "model.joblib")
    else:
        model.save(str(directory / "model"), serialization="safetensors")
    np.save(directory / "labels.npy", labels, allow_pickle=False)
    terms = model.get_topic_terms()
    summary = build_topic_summary(labels, messages, terms, vectors)
    save_topic_summary(directory / "topics.json", summary)
    write_cluster_assignments(directory / "assignments.csv", messages, truth, labels)
    words = [word for topic in summary["topics"] for word in topic["keywords"]]
    coherence_documents = model.coherence_documents(messages) if name == "lda" else messages
    return {
        "embedding": embedding if name == "bertopic" else None,
        "scoring_embedding": embedding if vectors is not None else None,
        **timings,
        "keyword_diversity": len(set(words)) / len(words) if words else None,
        "topic_coherence_npmi": topic_coherence_npmi(coherence_documents, terms),
        "topic_count": len(summary["topics"]),
        **cluster_scores(labels, vectors, truth, seed=seed, silhouette_sample_size=silhouette_sample_size),
    }
