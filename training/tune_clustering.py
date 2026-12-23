"""Search density-clustering parameters on a corpus with topic labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import ParameterGrid

from clustering.dbscan import DBSCANClusterer
from clustering.embeddings import EMBEDDING_MODELS
from clustering.hdbscan import HDBSCANClusterer
from clustering.reduction import make_umap
from training.benchmark_data import DATA_DIRECTORY, ROOT, read_rows
from training.benchmark_metrics import cluster_scores
from training.embedding_cache import FASTTEXT_MODEL, encode_cached


def _evaluate_grid(fit_predict, param_grid, truth):
    trials = []
    for parameters in ParameterGrid(param_grid):
        labels = fit_predict(parameters)
        scores = cluster_scores(labels, None, truth)
        trials.append({
            "parameters": parameters,
            "ari_all_messages": scores["ari_all_messages"],
            "nmi_all_messages": scores["nmi_all_messages"],
            "coverage": scores["coverage"],
            "cluster_count": scores["cluster_count"],
            "noise_count": scores["noise_count"],
        })

    # Exclude trivial outcomes such as one cluster or all noise.
    best = max(
        (trial for trial in trials if trial["cluster_count"] >= 2),
        key=lambda trial: (trial["ari_all_messages"], trial["coverage"]),
        default=None,
    )
    return {"best": best, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIRECTORY / "clustering.csv",
                        help="Labeled CSV with text and topic columns.")
    parser.add_argument("--embedding", choices=EMBEDDING_MODELS, default="paraphrase-multilingual-minilm-l12-v2")
    parser.add_argument("--fasttext-model", type=Path, default=FASTTEXT_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "clustering_tuning.json")
    parser.add_argument("--dbscan-eps", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
    parser.add_argument("--dbscan-min-samples", nargs="+", type=int, default=[2, 3, 5, 8])
    parser.add_argument("--hdbscan-min-cluster-size", nargs="+", type=int, default=[3, 5, 8, 10, 12])
    parser.add_argument("--hdbscan-min-samples", nargs="+", type=int, default=[1, 2, 3, 5])
    args = parser.parse_args()

    if any(not np.isfinite(eps) or eps <= 0 for eps in args.dbscan_eps):
        parser.error("--dbscan-eps values must be finite and greater than zero.")
    if any(value < 1 for value in (*args.dbscan_min_samples, *args.hdbscan_min_samples)):
        parser.error("min_samples values must be at least 1.")
    if any(value < 2 for value in args.hdbscan_min_cluster_size):
        parser.error("--hdbscan-min-cluster-size values must be at least 2.")

    rows = read_rows(args.dataset, "topic")
    truth = [row["topic"] for row in rows]
    if len(rows) < 3 or len(set(truth)) < 2:
        parser.error("The dataset must contain at least three messages and two topics.")

    messages = [row["text"] for row in rows]
    vectors, _ = encode_cached(messages, args.embedding, fasttext_model_path=args.fasttext_model)
    reduced = make_umap().fit_transform(vectors)
    report = {
        "dataset": str(args.dataset),
        "embedding": args.embedding,
        "sample_size": len(rows),
        "dbscan": _evaluate_grid(
            lambda params: DBSCANClusterer(**params).fit_predict(vectors),
            {"eps": args.dbscan_eps, "min_samples": args.dbscan_min_samples},
            truth,
        ),
        "hdbscan": _evaluate_grid(
            lambda params: HDBSCANClusterer(**params).fit_predict_reduced(reduced),
            {
                "min_cluster_size": args.hdbscan_min_cluster_size,
                "min_samples": args.hdbscan_min_samples,
            },
            truth,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for algorithm in ("dbscan", "hdbscan"):
        best = report[algorithm]["best"]
        print(f"{algorithm}: {json.dumps(best)}" if best else f"{algorithm}: no multi-cluster result")
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
