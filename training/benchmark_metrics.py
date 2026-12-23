"""Shared, defensive metrics and artifact writers for benchmark scripts."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    normalized_mutual_info_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    silhouette_score,
)


def classification_scores(y_true, y_pred, positive_probability=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or not len(y_true):
        raise ValueError("Classification metrics require equal-length non-empty 1D labels.")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else None

    probabilities = None
    if positive_probability is not None:
        probabilities = np.asarray(positive_probability, dtype=float).reshape(-1)
        if probabilities.shape != y_true.shape:
            raise ValueError("Positive-class probabilities must match y_true.")
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Positive-class probabilities must be finite and in [0, 1].")

    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "spam_precision": float(precision),
        "spam_recall": float(recall),
        "spam_f1": float(f1),
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if probabilities is not None and both_classes else None,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if probabilities is not None and both_classes else None,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": matrix.tolist(),
    }


def select_threshold(y_true, positive_probability, beta=1.0):
    """Select a decision threshold on validation data only."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(positive_probability, dtype=float).reshape(-1)
    if y_true.shape != probabilities.shape or y_true.ndim != 1 or not len(y_true):
        raise ValueError("Threshold selection requires equal-length non-empty arrays.")
    if len(np.unique(y_true)) != 2:
        raise ValueError("Threshold selection requires both validation classes.")
    if beta <= 0:
        raise ValueError("beta must be positive.")
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        return 0.5, {"validation_fbeta": None, "beta": beta}
    precision = precision[:-1]
    recall = recall[:-1]
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    scores = np.divide(
        (1 + beta_squared) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = int(np.argmax(scores))
    return float(thresholds[best]), {
        "validation_fbeta": float(scores[best]),
        "beta": float(beta),
    }


def cluster_scores(labels, vectors, truth, *, seed=42, silhouette_sample_size=2000):
    labels = np.asarray(labels)
    truth = np.asarray(truth)
    if labels.ndim != 1 or truth.ndim != 1 or labels.shape != truth.shape or not len(labels):
        raise ValueError("Cluster labels and ground truth must be equal-length non-empty 1D arrays.")

    assigned = labels != -1
    assigned_labels = labels[assigned]
    assigned_truth = truth[assigned]
    cluster_ids, cluster_sizes = np.unique(assigned_labels, return_counts=True)
    cluster_count = int(len(cluster_ids))
    assigned_count = int(assigned.sum())
    noise_count = int(len(labels) - assigned_count)

    silhouette = None
    silhouette_size = 0
    if vectors is not None and 1 < cluster_count < assigned_count:
        try:
            silhouette_size = (
                assigned_count if silhouette_sample_size is None
                else min(assigned_count, silhouette_sample_size)
            )
            silhouette = float(silhouette_score(
                np.asarray(vectors)[assigned],
                assigned_labels,
                metric="cosine",
                sample_size=silhouette_size if silhouette_size < assigned_count else None,
                random_state=seed,
            ))
        except (ValueError, FloatingPointError):
            silhouette = None
            silhouette_size = 0

    return {
        "cluster_count": cluster_count,
        "coverage": float(assigned.mean()),
        "noise_count": noise_count,
        "ari_all_messages": float(adjusted_rand_score(truth, labels)),
        "nmi_all_messages": float(normalized_mutual_info_score(truth, labels)),
        "ari_assigned": float(adjusted_rand_score(assigned_truth, assigned_labels)) if assigned_count > 1 else None,
        "nmi_assigned": float(normalized_mutual_info_score(assigned_truth, assigned_labels)) if assigned_count > 1 else None,
        "silhouette_cosine_assigned": silhouette,
        "silhouette_sample_size": silhouette_size,
        "largest_cluster_share": float(cluster_sizes.max() / assigned_count) if assigned_count else None,
        "smallest_cluster_size": int(cluster_sizes.min()) if assigned_count else None,
        "cluster_sizes": {str(cluster): int(size) for cluster, size in zip(cluster_ids, cluster_sizes)},
    }


def write_classification_predictions(path, texts, y_true, y_pred, positive_probability):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probabilities = np.asarray(positive_probability, dtype=float).reshape(-1)
    if not (len(texts) == len(y_true) == len(y_pred) == len(probabilities)):
        raise ValueError("Prediction artifact inputs must have equal lengths.")
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("text", "true_label", "predicted_label", "spam_probability", "correct"))
        for text, actual, predicted, probability in zip(texts, y_true, y_pred, probabilities):
            writer.writerow((text, int(actual), int(predicted), float(probability), int(actual) == int(predicted)))


def write_cluster_assignments(path, texts, truth, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (len(texts) == len(truth) == len(labels)):
        raise ValueError("Cluster assignment inputs must have equal lengths.")
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("text", "true_topic", "cluster"))
        writer.writerows((text, actual, int(cluster)) for text, actual, cluster in zip(texts, truth, labels))


def topic_coherence_npmi(messages, topic_terms):
    """Mean pairwise normalized PMI of topic keywords over the evaluated corpus."""
    documents = [
        " " + " ".join(re.findall(r"\w+", str(message).lower())) + " "
        for message in messages
    ]
    document_count = len(documents)
    if document_count < 2:
        return None

    scores = []
    for keywords in topic_terms.values():
        keywords = list(dict.fromkeys(str(word).lower().strip() for word in keywords if str(word).strip()))
        for index, first in enumerate(keywords):
            first_phrase = " " + " ".join(re.findall(r"\w+", first)) + " "
            if first_phrase == "  ":
                continue
            first_docs = {
                doc_index for doc_index, document in enumerate(documents)
                if first_phrase in document
            }
            if not first_docs:
                continue
            for second in keywords[index + 1:]:
                second_phrase = " " + " ".join(re.findall(r"\w+", second)) + " "
                if not second_phrase or second_phrase == first_phrase:
                    continue
                second_docs = {
                    doc_index for doc_index, document in enumerate(documents)
                    if second_phrase in document
                }
                if not second_docs:
                    continue
                cooccurrence = len(first_docs & second_docs)
                if not cooccurrence:
                    scores.append(-1.0)
                    continue
                p_first = len(first_docs) / document_count
                p_second = len(second_docs) / document_count
                p_pair = cooccurrence / document_count
                denominator = -math.log(p_pair)
                if denominator == 0:
                    scores.append(1.0)
                else:
                    scores.append(
                        math.log(p_pair / (p_first * p_second)) / denominator
                    )
    return float(np.mean(scores)) if scores else None


def build_topic_summary(labels, messages, terms, vectors=None, examples_per_topic=3):
    labels = np.asarray(labels, dtype=int)
    vectors = np.asarray(vectors) if vectors is not None else None
    summary = []
    for topic in np.unique(labels):
        if topic == -1:
            continue
        indices = np.flatnonzero(labels == topic)
        selected = indices[:examples_per_topic]
        if vectors is not None and len(indices) > examples_per_topic:
            topic_vectors = vectors[indices]
            centroid = topic_vectors.mean(axis=0)
            denominator = np.linalg.norm(topic_vectors, axis=1) * np.linalg.norm(centroid)
            similarity = np.divide(
                topic_vectors @ centroid,
                denominator,
                out=np.zeros(len(indices), dtype=float),
                where=denominator > 0,
            )
            selected = indices[np.argsort(-similarity, kind="stable")[:examples_per_topic]]
        summary.append({
            "topic": int(topic),
            "size": int(len(indices)),
            "keywords": list(terms.get(int(topic), [])),
            "examples": [str(messages[index]) for index in selected],
        })

    noise = np.flatnonzero(labels == -1)
    return {
        "topics": summary,
        "noise_count": int(len(noise)),
        "noise_examples": [str(messages[index]) for index in noise[:examples_per_topic]],
    }


def save_topic_summary(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
