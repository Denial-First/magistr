"""Persistent embedding cache shared by clustering, topics and vectorization."""

import hashlib
import json
import shutil
from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from clustering.embeddings import SentenceTransformerEncoder, create_encoder
from training.benchmark_data import ROOT
from training.benchmark_timing import timed_call, timed_repeats


FASTTEXT_MODEL = ROOT / "models" / "fasttext-uk-vectors" / "model.bin"
CACHE_DIRECTORY = ROOT / ".cache" / "embeddings"
TIMING_VERSION = 2


def encode_and_time(
    messages, name: str, *, fasttext_model_path=FASTTEXT_MODEL, model_path=None,
    repeats: int | None = None,
):
    """Warm up the encoder before measuring full passes over the messages."""
    import_module("fasttext" if name == "fasttext" else "sentence_transformers")
    started = perf_counter()
    if model_path is None:
        encoder = create_encoder(name, fasttext_model_path=fasttext_model_path)
    else:
        encoder = SentenceTransformerEncoder.load(model_path)
    load_seconds = perf_counter() - started

    encode = encoder.encode
    if isinstance(encoder, SentenceTransformerEncoder):
        encode = partial(encoder.encode, show_progress_bar=False)
    if len(messages):
        encode(messages if repeats is not None else messages[:32])

    timing = {
        "model_load_seconds": load_seconds,
        "timing_version": TIMING_VERSION,
    }
    if repeats is None:
        vectors, timing["encode_seconds"] = timed_call(encode, messages)
    else:
        vectors, summary = timed_repeats(encode, messages, repeats=repeats)
        timing.update(encode_seconds=summary["mean_seconds"], encode_timing=summary)
    return encoder, vectors, timing


def _cache_key(messages, name: str, fasttext_model_path):
    inputs = {
        "model": name,
        "texts": list(messages),
        "normalize_embeddings": name != "fasttext",
    }
    if name == "fasttext":
        model_path = Path(fasttext_model_path).resolve()
        stat = model_path.stat()
        inputs["fasttext_model"] = [str(model_path), stat.st_size, stat.st_mtime_ns]
    payload = json.dumps(
        inputs,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def encode_cached(
    messages, name: str, *, cache_directory=CACHE_DIRECTORY, fasttext_model_path=FASTTEXT_MODEL,
    measure=False,
):
    """Encode once and reuse exact vectors across benchmark modules."""
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    key = _cache_key(messages, name, fasttext_model_path)
    directory = cache_directory / name / key
    vector_path = directory / "vectors.npy"
    metadata_path = directory / "metadata.json"
    encoder_path = directory / ("encoder.bin" if name == "fasttext" else "encoder")

    if not measure and vector_path.is_file():
        vectors = np.load(vector_path, allow_pickle=False)
        if vectors.ndim == 2 and vectors.shape[0] == len(messages) and np.isfinite(vectors).all():
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.is_file() else {}
            )
            has_warm_timing = metadata.get("timing_version") == TIMING_VERSION
            load_seconds = float(metadata["model_load_seconds"]) if has_warm_timing else None
            encode_seconds = float(metadata["encode_seconds"]) if has_warm_timing else None
            return vectors, {
                "embedding": name,
                "dimensions": int(vectors.shape[1]),
                "model_load_seconds": 0.0,
                "encode_seconds": 0.0,
                "uncached_model_load_seconds": load_seconds,
                "uncached_encode_seconds": encode_seconds,
                "zero_vector_count": int((np.linalg.norm(vectors, axis=1) == 0).sum()),
                "cache_hit": True,
                "cache_key": key,
                "cache_seconds_saved": (
                    load_seconds + encode_seconds
                    if load_seconds is not None and encode_seconds is not None else None
                ),
                "model_artifact": str(encoder_path) if encoder_path.exists() else None,
            }

    directory.mkdir(parents=True, exist_ok=True)
    existing_model = (
        encoder_path
        if name != "fasttext" and (encoder_path / "modules.json").is_file() else None
    )
    encoder, encoded, timing = encode_and_time(
        messages, name, fasttext_model_path=fasttext_model_path, model_path=existing_model,
    )
    vectors = np.asarray(encoded, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape[0] != len(messages) or not vectors.shape[1]:
        raise ValueError(f"Encoder {name!r} returned invalid shape {vectors.shape}.")
    if not np.isfinite(vectors).all():
        raise ValueError(f"Encoder {name!r} returned non-finite vectors.")

    metadata = {
        "model": name,
        "cache_key": key,
        "sample_count": len(messages),
        "dimensions": int(vectors.shape[1]),
        **timing,
        "uncached_model_load_seconds": timing["model_load_seconds"],
        "uncached_encode_seconds": timing["encode_seconds"],
    }
    with TemporaryDirectory(dir=directory) as temporary_dir:
        temporary = Path(temporary_dir)
        if name == "fasttext" and not encoder_path.is_file():
            shutil.copyfile(fasttext_model_path, temporary / encoder_path.name)
            (temporary / encoder_path.name).replace(encoder_path)
        elif name != "fasttext" and existing_model is None:
            encoder.save(encoder_path)

        temporary_vectors = temporary / vector_path.name
        temporary_metadata = temporary / metadata_path.name
        np.save(temporary_vectors, vectors, allow_pickle=False)
        temporary_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_metadata.replace(metadata_path)
        temporary_vectors.replace(vector_path)

    return vectors, {
        **metadata,
        "zero_vector_count": int((np.linalg.norm(vectors, axis=1) == 0).sum()),
        "cache_hit": False,
        "model_artifact": str(encoder_path),
    }
