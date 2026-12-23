"""Evaluate saved classifiers and compare each text representation."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.benchmark_data import ROOT
from training.benchmark_runner import BenchmarkConfig, run_comparison, run_module as run_benchmark


# Edit these constants to configure the comparison.
CLASSIFIER_SOURCE_DIRECTORY = ROOT / "results" / "artifacts" / "classification"
OUTPUT_DIRECTORY = ROOT / "results_trained"
ARTIFACT_DIRECTORY = OUTPUT_DIRECTORY / "artifacts"
SAMPLE_LIMIT = 5000
TIMING_REPEATS = 5
PREDICTION_BATCH_SIZE = 16
SEED = 42
FASTTEXT_MODEL = ROOT / "models" / "fasttext-uk-vectors" / "model.bin"
VECTOR_CLUSTERER = "kmeans"
CLUSTERS = 6
TOPICS = 6


def configuration():
    return BenchmarkConfig(
        output_directory=OUTPUT_DIRECTORY,
        artifact_directory=ARTIFACT_DIRECTORY,
        fasttext_model=FASTTEXT_MODEL,
        sample_limit=SAMPLE_LIMIT,
        seed=SEED,
        vector_clusterer=VECTOR_CLUSTERER,
        clusters=CLUSTERS,
        topics=TOPICS,
        classifier_source=CLASSIFIER_SOURCE_DIRECTORY,
        timing_repeats=TIMING_REPEATS,
        prediction_batch_size=PREDICTION_BATCH_SIZE,
    )


def run_module(module, path):
    return run_benchmark(module, path, configuration())


def main(argv=None):
    run_comparison(configuration(), argv)


if __name__ == "__main__":
    main()
