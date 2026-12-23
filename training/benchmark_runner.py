"""Run selected benchmarks and persist progress and per-method reports."""

import argparse
import gc
import json
import traceback
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

from training.benchmark_classification import (
    CLASSIFIERS, evaluate_saved_classifier, evaluate_training, prepare_classification,
)
from training.benchmark_clustering import CLUSTERERS, evaluate_cluster
from training.benchmark_data import DATA_DIRECTORY, MODULES, fingerprint, prepare_datasets, read_rows, sample_topics, write_rows
from training.benchmark_topics import evaluate_topic
from training.benchmark_vectorization import REPRESENTATIONS, evaluate_encoding, retrieval_scores


@dataclass(frozen=True)
class BenchmarkConfig:
    output_directory: Path
    artifact_directory: Path
    fasttext_model: Path
    sample_limit: int
    seed: int
    vector_clusterer: str
    clusters: int
    topics: int
    embedding: str = REPRESENTATIONS[0]
    classifier_source: Path | None = None
    epochs: int = 3
    timing_repeats: int = 5
    prediction_batch_size: int = 16


def print_metrics(name, result):
    print(f"{name}: {json.dumps(result, ensure_ascii=False, default=str, allow_nan=False)}", flush=True)


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8",
    )
    temporary.replace(path)


def error_details(error):
    message = str(error).splitlines()
    return {"error_type": type(error).__name__, "error": message[0][:240] if message else type(error).__name__}


def run_classification(config, dataset_path, split_path, report, directory, record):
    source = config.classifier_source
    splits, report["dataset"] = prepare_classification(
        dataset_path, split_path, seed=config.seed, sample_limit=config.sample_limit, require_disjoint=source is None,
    )
    if source is None:
        evaluate = partial(evaluate_training, split_path=split_path, seed=config.seed, epochs=config.epochs)
    else:
        evaluate = partial(
            evaluate_saved_classifier, model_source=source, batch_size=config.prediction_batch_size,
            repeats=config.timing_repeats,
        )
    for name in CLASSIFIERS:
        record(name, partial(evaluate, name, splits, directory=directory(name)))


def run_topic_corpus(module, config, dataset_path, report, directory, record, checkpoint):
    rows = sample_topics(read_rows(dataset_path, "topic"), config.sample_limit, config.seed)
    messages = [row["text"] for row in rows]
    truth = [row["topic"] for row in rows]
    report["dataset"].update(
        source_sha256=fingerprint(dataset_path), topic_counts=dict(Counter(truth)), sample_size=len(rows),
    )

    trained = config.classifier_source is not None
    silhouette_sample_size = None if trained else 2000
    topic = partial(
        evaluate_topic, rows=rows, seed=config.seed, n_topics=config.topics,
        silhouette_sample_size=silhouette_sample_size,
    )
    cluster = partial(
        evaluate_cluster, rows=rows, seed=config.seed, n_clusters=config.clusters,
        kmeans_n_init=10 if trained else 20, silhouette_sample_size=silhouette_sample_size,
    )

    if module == "topics" and trained:
        record("lda", partial(topic, "lda", directory=directory("lda")))

    representations = REPRESENTATIONS if trained or module == "vectorization" else (config.embedding,)
    for embedding in representations:
        encoding_name = f"encoding/{embedding}"
        encoding_directory = directory(encoding_name)
        measurement = {"method": encoding_name, "embedding": embedding}
        vectors = None
        if embedding == "fasttext" and not config.fasttext_model.is_file():
            measurement.update(status="unavailable", reason=f"FastText model file not found: {config.fasttext_model}")
        else:
            try:
                write_rows(encoding_directory / "messages.csv", rows, ("text", "topic"))
                vectors, timing = evaluate_encoding(
                    messages, embedding, encoding_directory, fasttext_model=config.fasttext_model,
                    use_cache=not trained, measure=module == "vectorization", repeats=config.timing_repeats,
                )
                measurement.update(status="ok", **timing)
            except Exception as error:
                traceback.print_exc()
                measurement.update(status="error", **error_details(error))

        save_report(encoding_directory / "metrics.json", measurement)
        print_metrics(encoding_name, measurement)
        report["representations"][embedding] = measurement
        checkpoint()

        if module == "topics" and not trained:
            record("lda", partial(topic, "lda", directory=directory("lda"), vectors=vectors, embedding=embedding))

        if module == "clustering":
            methods = [(f"{name}/{embedding}" if trained else name, name) for name in CLUSTERERS]
        elif module == "topics":
            methods = [(f"bertopic/{embedding}" if trained else "bertopic", "bertopic")]
        else:
            methods = [(embedding, config.vector_clusterer)]

        for method, algorithm in methods:
            if measurement["status"] != "ok":
                record(method, lambda: measurement)
            elif module == "topics":
                record(method, partial(topic, algorithm, directory=directory(method), vectors=vectors, embedding=embedding))
            elif module == "clustering":
                record(method, partial(cluster, algorithm, vectors, directory=directory(method), embedding=embedding))
            else:
                record(method, lambda: {
                    **cluster(algorithm, vectors, directory=directory(method), embedding=embedding),
                    **retrieval_scores(vectors, truth),
                })


def run_module(module, path, config):
    started = perf_counter()
    dataset_path = DATA_DIRECTORY / f"{module}.csv"
    report = {"module": module, "status": "running", "dataset": {}, "representations": {}, "results": []}

    def directory(method):
        result = config.artifact_directory / module / method
        result.mkdir(parents=True, exist_ok=True)
        return result

    def checkpoint():
        save_report(path, report)

    def record(method, action):
        print(f"Running {method}", flush=True)
        try:
            result = {"status": "ok", **action(), "method": method}
        except Exception as error:
            traceback.print_exc()
            result = {"method": method, "status": "error", **error_details(error)}
        print_metrics(method, result)
        save_report(directory(method) / "metrics.json", result)
        report["results"].append(result)
        checkpoint()
        gc.collect()

    checkpoint()
    if module == "classification":
        run_classification(config, dataset_path, path.parent / "classification_splits.csv", report, directory, record)
    else:
        run_topic_corpus(module, config, dataset_path, report, directory, record, checkpoint)

    statuses = {result["status"] for result in report["results"]}
    report["status"] = "complete" if statuses == {"ok"} else "partial" if "ok" in statuses else "error"
    report["total_seconds"] = perf_counter() - started
    checkpoint()
    print_metrics(module, report)
    print(f"Report saved to {path}", flush=True)
    return report


def run_comparison(config, argv=None):
    parser = argparse.ArgumentParser(description="Run benchmarks for text analysis methods.")
    parser.add_argument(
        "--module", action="append", choices=MODULES,
        help="Run only this module. Repeat to select multiple modules. The default runs all modules.",
    )
    args = parser.parse_args(argv)
    selected = tuple(module for module in MODULES if args.module is None or module in args.module)
    prepare_datasets(selected)
    summary = {"reports": {}}
    for module in selected:
        path = config.output_directory / f"{module}.json"
        try:
            report = run_module(module, path, config)
        except Exception as error:
            traceback.print_exc()
            report = {"module": module, "status": "error", **error_details(error)}
            save_report(path, report)
            print_metrics(module, report)
        summary["reports"][module] = report
        save_report(config.output_directory / "comparison.json", summary)
