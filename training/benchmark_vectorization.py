"""Benchmark text encoders and evaluate topic retrieval from their vectors."""

import shutil

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from training.embedding_cache import encode_and_time, encode_cached


REPRESENTATIONS = (
    "all-minilm-l6-v2",
    "paraphrase-multilingual-minilm-l12-v2",
    "ukr-paraphrase-multilingual-mpnet-base",
    "fasttext",
)


def evaluate_encoding(messages, name, directory, *, fasttext_model, use_cache, measure, repeats):
    if use_cache:
        vectors, timing = encode_cached(messages, name, fasttext_model_path=fasttext_model, measure=measure)
    else:
        encoder, encoded, timing = encode_and_time(
            messages, name, fasttext_model_path=fasttext_model, repeats=repeats if measure else None,
        )
        vectors = np.asarray(encoded)
        if vectors.ndim != 2 or vectors.shape[0] != len(messages) or not vectors.shape[1]:
            raise ValueError(f"Encoder {name!r} returned invalid shape {vectors.shape}.")
        if not np.isfinite(vectors).all():
            raise ValueError(f"Encoder {name!r} returned non-finite vectors.")
        if name == "fasttext":
            shutil.copyfile(fasttext_model, directory / "encoder.bin")
        else:
            encoder.save(directory / "encoder")
        timing = {
            "embedding": name,
            "dimensions": vectors.shape[1],
            "zero_vector_count": int((np.linalg.norm(vectors, axis=1) == 0).sum()),
            **timing,
        }
    np.save(directory / "vectors.npy", vectors, allow_pickle=False)
    return vectors, timing


def retrieval_scores(vectors, truth):
    truth = np.asarray(truth)
    if len(truth) < 2 or len(vectors) != len(truth):
        raise ValueError("Retrieval evaluation requires at least two aligned vectors and labels.")
    k = min(5, len(truth) - 1)
    # Preserve input order for equal similarities while bounding matrix memory.
    correct = np.empty((len(truth), k), dtype=bool)
    for start in range(0, len(truth), 256):
        stop = min(start + 256, len(truth))
        similarities = cosine_similarity(vectors[start:stop], vectors)
        similarities[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        ranked = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
        correct[start:stop] = truth[ranked] == truth[start:stop, None]
    return {
        "same_topic_nearest_neighbor_accuracy": float(correct[:, 0].mean()),
        "same_topic_precision_at_5": float(correct.mean()),
        "retrieval_k": k,
    }
