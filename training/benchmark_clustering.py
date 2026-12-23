"""Benchmark clustering algorithms on precomputed vectors."""

from functools import partial

import joblib
import numpy as np

from training.benchmark_metrics import cluster_scores, write_cluster_assignments
from training.benchmark_timing import timed_fit


CLUSTERERS = ("dbscan", "hdbscan", "kmeans")


def make_clusterer(name, seed, parameters):
    if name == "dbscan":
        from clustering.dbscan import DBSCANClusterer

        return DBSCANClusterer(**parameters)
    if name == "hdbscan":
        from clustering.hdbscan import HDBSCANClusterer

        return HDBSCANClusterer(random_state=seed, **parameters)
    if name == "kmeans":
        from clustering.kmeans import KMeansControlClusterer

        return KMeansControlClusterer(random_state=seed, **parameters)
    raise ValueError(f"Unknown clusterer: {name}")


def evaluate_cluster(
    name, vectors, rows, directory, embedding, *, seed, n_clusters,
    kmeans_n_init, silhouette_sample_size,
):
    parameters = {"n_clusters": n_clusters, "n_init": kmeans_n_init} if name == "kmeans" else {}
    algorithm, labels, timings = timed_fit(
        partial(make_clusterer, name, seed, parameters),
        lambda model: model.fit_predict(vectors),
        lambda model: model.fit_predict(vectors[:max(32, n_clusters)]),
    )
    labels = np.asarray(labels)
    truth = [row["topic"] for row in rows]
    joblib.dump(algorithm, directory / "clusterer.joblib")
    np.save(directory / "labels.npy", labels, allow_pickle=False)
    write_cluster_assignments(directory / "assignments.csv", [row["text"] for row in rows], truth, labels)
    return {
        "algorithm": name,
        "embedding": embedding,
        "parameters": parameters,
        **timings,
        **cluster_scores(labels, vectors, truth, seed=seed, silhouette_sample_size=silhouette_sample_size),
    }
