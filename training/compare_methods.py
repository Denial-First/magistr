"""Train classifiers and compare text analysis methods."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.benchmark_data import ROOT
from training.benchmark_runner import BenchmarkConfig, run_comparison, run_module as run_benchmark


# Edit these constants to configure the comparison.
OUTPUT_DIRECTORY = ROOT / "results"
ARTIFACT_DIRECTORY = OUTPUT_DIRECTORY / "artifacts"
SAMPLE_LIMIT = 1000
SEED = 42
EPOCHS = 3
EMBEDDING = "all-minilm-l6-v2"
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
        embedding=EMBEDDING,
        vector_clusterer=VECTOR_CLUSTERER,
        clusters=CLUSTERS,
        topics=TOPICS,
        epochs=EPOCHS,
    )


def run_module(module, path):
    return run_benchmark(module, path, configuration())


def main(argv=None):
    run_comparison(configuration(), argv)


if __name__ == "__main__":
    main()
